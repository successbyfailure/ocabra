#include "ocabra_recorder.h"

#ifdef USE_ESP32

#include "esphome/components/json/json_util.h"
#include "esphome/components/wifi/wifi_component.h"
#include "esphome/core/hal.h"
#include "esphome/core/helpers.h"
#include "esphome/core/log.h"

#include <esp_crt_bundle.h>
#include <driver/gpio.h>
#include <nvs.h>

#include <cinttypes>
#include <cmath>
#include <cstdlib>

namespace esphome::ocabra_recorder {

static const char *const TAG = "ocabra_recorder";
static const char *const FIRMWARE_VERSION = "0.3.0";
static const char *const NVS_NAMESPACE = "ocabra";

static constexpr uint32_t SAMPLE_RATE = 16000;
static constexpr size_t BYTES_PER_MS = SAMPLE_RATE * 2 / 1000;  // 16 bits, mono
static constexpr size_t RING_BUFFER_BYTES = SAMPLE_RATE * 2;     // 1 s
static constexpr size_t SEND_CHUNK_BYTES = 2048;
static constexpr uint32_t MAX_RECORD_MS = 120000;
static constexpr uint32_t LEVEL_PERIOD_MS = 250;
static constexpr uint32_t LEVEL_MEASURE_MS = 100;
static constexpr uint32_t RESTART_AFTER_CLOSE_MS = 3000;
static constexpr float ADC_GAIN_MIN_DB = 0.0f;
static constexpr float ADC_GAIN_MAX_DB = 37.5f;
static constexpr int32_t GAIN_FACTOR_MAX = 64;
static constexpr uint32_t LED_PERIOD_MS = 30;
static constexpr uint8_t LED_MAX = 60;  // brillo máximo (0–255): que no deslumbre
static constexpr uint32_t COUNTDOWN_STEP_MS = 700;
static constexpr uint32_t RGB_WHITE = 0xFFFFFF;
static constexpr uint32_t RGB_BLUE = 0x2060FF;

static std::string nvs_string(nvs_handle_t handle, const char *key) {
  size_t len = 0;
  if (nvs_get_str(handle, key, nullptr, &len) != ESP_OK || len == 0)
    return "";
  std::string value(len, '\0');
  if (nvs_get_str(handle, key, value.data(), &len) != ESP_OK)
    return "";
  value.resize(len - 1);  // sin el '\0'
  return value;
}

void OcabraRecorder::setup() {
  this->load_nvs_();
  this->apply_saved_gain_();
  this->apply_nvs_hardware_();
  this->setup_led_();
#ifdef USE_BINARY_SENSOR
  if (this->button_ != nullptr) {
    this->button_->add_on_state_callback([this](bool pressed) {
      if (pressed)
        this->button_pressed_ = true;
    });
  }
#endif
  this->ring_buffer_ = ring_buffer::RingBuffer::create(RING_BUFFER_BYTES);
  if (this->ring_buffer_ == nullptr) {
    ESP_LOGE(TAG, "No hay memoria para el búfer de audio");
    this->mark_failed();
    return;
  }
  this->mic_source_->add_data_callback([this](const microphone::AudioCapture &capture) {
    const auto *samples = reinterpret_cast<const int16_t *>(capture.data.data());
    const size_t count = capture.data.size() / 2;
    uint64_t sum = 0;
    for (size_t i = 0; i < count; i++)
      sum += static_cast<int32_t>(samples[i]) * static_cast<int32_t>(samples[i]);
    this->level_sum_sq_ += sum;
    this->level_samples_ += count;
    if (this->capturing_)
      this->ring_buffer_->write(capture.data.data(), capture.data.size());
  });
}

void OcabraRecorder::load_nvs_() {
  nvs_handle_t handle;
  if (nvs_open(NVS_NAMESPACE, NVS_READWRITE, &handle) != ESP_OK) {
    ESP_LOGW(TAG, "Sin configuración de oCabra en NVS; uso la del YAML");
    return;
  }
  const std::string url = nvs_string(handle, "url");
  const std::string token = nvs_string(handle, "token");
  if (!url.empty())
    this->url_ = url;
  if (!token.empty())
    this->token_ = token;
  // El WiFi que oCabra grabó al instalar: se pasa a la configuración de
  // ESPHome una sola vez y se borra de aquí.
  const std::string ssid = nvs_string(handle, "ssid");
  if (!ssid.empty()) {
    const std::string password = nvs_string(handle, "pass");
    ESP_LOGI(TAG, "WiFi de la instalación: %s", ssid.c_str());
    wifi::global_wifi_component->save_wifi_sta(ssid, password);
    nvs_erase_key(handle, "ssid");
    nvs_erase_key(handle, "pass");
    nvs_commit(handle);
  }
  nvs_close(handle);
}

void OcabraRecorder::start_client_() {
  this->auth_header_ = "Authorization: Bearer " + this->token_ + "\r\n";
  esp_websocket_client_config_t config{};
  config.uri = this->url_.c_str();
  config.headers = this->auth_header_.c_str();
  config.crt_bundle_attach = esp_crt_bundle_attach;
  config.reconnect_timeout_ms = 5000;
  config.network_timeout_ms = 10000;
  config.buffer_size = 4096;
  config.task_stack = 6144;
  this->client_ = esp_websocket_client_init(&config);
  if (this->client_ == nullptr) {
    ESP_LOGE(TAG, "No se pudo crear el cliente WebSocket");
    this->mark_failed();
    return;
  }
  esp_websocket_register_events(this->client_, WEBSOCKET_EVENT_ANY, &OcabraRecorder::event_handler_, this);
  esp_websocket_client_start(this->client_);
  ESP_LOGI(TAG, "Conectando a %s", this->url_.c_str());
}

void OcabraRecorder::event_handler_(void *arg, esp_event_base_t base, int32_t event_id, void *event_data) {
  auto *self = static_cast<OcabraRecorder *>(arg);
  auto *data = static_cast<esp_websocket_event_data_t *>(event_data);
  switch (event_id) {
    case WEBSOCKET_EVENT_CONNECTED:
      self->connected_ = true;
      self->hello_pending_ = true;
      break;
    case WEBSOCKET_EVENT_DISCONNECTED:
      self->connected_ = false;
      break;
    case WEBSOCKET_EVENT_CLOSED:
      self->connected_ = false;
      self->closed_by_server_ = true;
      break;
    case WEBSOCKET_EVENT_DATA:
      if (data->op_code == 0x1 || (data->op_code == 0x0 && !self->partial_.empty())) {
        if (data->payload_offset == 0)
          self->partial_.clear();
        self->partial_.append(data->data_ptr, data->data_len);
        if (data->payload_offset + data->data_len >= data->payload_len) {
          std::lock_guard<std::mutex> lock(self->inbox_mutex_);
          self->inbox_.push_back(std::move(self->partial_));
          self->partial_.clear();
        }
      }
      break;
    default:
      break;
  }
}

void OcabraRecorder::loop() {
  const uint32_t now = millis();
  if (now - this->last_level_ms_ >= LEVEL_MEASURE_MS) {
    this->last_level_ms_ = now;
    const uint32_t n = this->level_samples_.exchange(0);
    const uint64_t sum = this->level_sum_sq_.exchange(0);
    if (n > 0) {
      const double rms = std::sqrt(static_cast<double>(sum) / n) / 32768.0;
      this->last_level_dbfs_ = rms > 0 ? static_cast<float>(20.0 * std::log10(rms)) : -120.0f;
    } else if (!this->mic_running_) {
      this->last_level_dbfs_ = -120.0f;
    }
  }
  if (this->always_listen_ && !this->mic_running_)
    this->begin_capture_();
  if (now - this->last_led_ms_ >= LED_PERIOD_MS) {
    this->last_led_ms_ = now;
    this->update_led_(now);
  }
  if (this->button_pressed_.exchange(false) && this->connected_)
    this->send_text_("{\"type\":\"button\"}");
  if (this->countdown_left_ > 0 && now >= this->countdown_next_ms_) {
    this->flash_(RGB_WHITE, 250);
    this->countdown_left_--;
    this->countdown_next_ms_ = now + COUNTDOWN_STEP_MS;  // tras el último destello, a grabar
  } else if (this->countdown_left_ == 0 && this->pending_ms_ > 0 && now >= this->countdown_next_ms_) {
    const uint32_t ms = this->pending_ms_;
    this->pending_ms_ = 0;
    this->start_record_(this->pending_id_, ms);
  }
  if (this->client_ == nullptr) {
    if (!this->url_.empty() && !this->token_.empty() && wifi::global_wifi_component->is_connected())
      this->start_client_();
    return;
  }
  if (this->closed_by_server_.exchange(false)) {
    this->closed_at_ms_ = millis();
    ESP_LOGW(TAG, "oCabra cerró la conexión; se vuelve a conectar en unos segundos");
  }
  if (this->closed_at_ms_ != 0 && millis() - this->closed_at_ms_ >= RESTART_AFTER_CLOSE_MS) {
    this->closed_at_ms_ = 0;
    esp_websocket_client_stop(this->client_);
    esp_websocket_client_start(this->client_);
  }
  if (!this->connected_) {
    if (this->record_remaining_ > 0) {
      ESP_LOGW(TAG, "Conexión perdida durante una grabación");
      this->record_remaining_ = 0;
      this->capturing_ = false;
      this->end_capture_();
    }
    return;
  }
  if (this->hello_pending_.exchange(false))
    this->send_hello_();

  std::vector<std::string> inbox;
  {
    std::lock_guard<std::mutex> lock(this->inbox_mutex_);
    inbox.swap(this->inbox_);
  }
  for (const auto &text : inbox)
    this->handle_message_(text);

  if (this->record_remaining_ > 0) {
    uint8_t chunk[SEND_CHUNK_BYTES];
    size_t want = std::min(this->record_remaining_, SEND_CHUNK_BYTES);
    size_t got = this->ring_buffer_->read(chunk, want, 0);
    if (got > 0) {
      esp_websocket_client_send_bin(this->client_, reinterpret_cast<const char *>(chunk), got, pdMS_TO_TICKS(5000));
      this->record_remaining_ -= got;
      this->record_sent_ += got;
      if (this->record_remaining_ == 0) {
        this->capturing_ = false;
        char msg[128];
        snprintf(msg, sizeof(msg), "{\"type\":\"recorded\",\"id\":\"%s\",\"bytes\":%u}", this->record_id_.c_str(),
                 static_cast<unsigned>(this->record_sent_));
        this->send_text_(msg);
        ESP_LOGI(TAG, "Grabación %s: %u bytes", this->record_id_.c_str(), static_cast<unsigned>(this->record_sent_));
        if (!this->monitor_)
          this->end_capture_();
      }
    }
  }

  if (this->monitor_ && now - this->last_level_sent_ms_ >= LEVEL_PERIOD_MS) {
    this->last_level_sent_ms_ = now;
    char msg[64];
    snprintf(msg, sizeof(msg), "{\"type\":\"level\",\"dbfs\":%.1f}", this->last_level_dbfs_);
    this->send_text_(msg);
  }
}

void OcabraRecorder::handle_message_(const std::string &text) {
  json::parse_json(text, [this](JsonObject root) -> bool {
    const std::string type = root["type"] | "";
    if (type == "record") {
      const uint32_t ms = std::min<uint32_t>(root["ms"] | 0, MAX_RECORD_MS);
      if (ms == 0)
        return true;
      const std::string id = root["id"] | "";
      const uint8_t countdown = std::min<uint8_t>(root["countdown"] | 0, 5);
      if (countdown > 0) {
        this->pending_id_ = id;
        this->pending_ms_ = ms;
        this->countdown_left_ = countdown;
        this->countdown_next_ms_ = millis();
      } else {
        this->start_record_(id, ms);
      }
    } else if (type == "signal") {
      const std::string what = root["what"] | "";
      if (what == "detection")
        this->flash_(RGB_BLUE, 500);
    } else if (type == "stop") {
      this->countdown_left_ = 0;
      this->pending_ms_ = 0;
      this->record_remaining_ = 0;
      this->capturing_ = false;
      if (!this->monitor_)
        this->end_capture_();
    } else if (type == "gain") {
      if (this->adc_ != nullptr && !root["db"].isNull()) {
        float db = root["db"].as<float>();
        db = std::max(ADC_GAIN_MIN_DB, std::min(ADC_GAIN_MAX_DB, db));
        this->adc_->set_mic_gain(db);
      }
      if (!root["factor"].isNull()) {
        int32_t factor = root["factor"].as<int32_t>();
        this->mic_source_->set_gain_factor(std::max<int32_t>(1, std::min(GAIN_FACTOR_MAX, factor)));
      }
      this->save_gain_();
      this->send_gain_();
    } else if (type == "monitor") {
      this->monitor_ = root["on"] | false;
      if (this->monitor_)
        this->begin_capture_();
      else if (this->record_remaining_ == 0)
        this->end_capture_();
    }
    return true;
  });
}

void OcabraRecorder::begin_capture_() {
  if (!this->mic_running_) {
    this->mic_source_->start();
    this->mic_running_ = true;
  }
}

void OcabraRecorder::end_capture_() {
  if (this->mic_running_ && !this->always_listen_) {
    this->mic_source_->stop();
    this->mic_running_ = false;
  }
}

void OcabraRecorder::send_hello_() {
  char mac[MAC_ADDRESS_PRETTY_BUFFER_SIZE];
  get_mac_address_pretty_into_buffer(mac);
  char msg[256];
  snprintf(msg, sizeof(msg),
           "{\"type\":\"hello\",\"board\":\"%s\",\"fw\":\"%s\",\"mac\":\"%s\",\"sample_rate\":%" PRIu32
           ",\"bits\":16,\"channels\":1}",
           this->board_.c_str(), FIRMWARE_VERSION, mac, SAMPLE_RATE);
  this->send_text_(msg);
  this->send_gain_();
  ESP_LOGI(TAG, "Conectado a oCabra");
}

void OcabraRecorder::send_gain_() {
  char msg[160];
  if (this->adc_ != nullptr) {
    snprintf(msg, sizeof(msg),
             "{\"type\":\"gain\",\"db\":%.1f,\"db_min\":%.1f,\"db_max\":%.1f,\"factor\":%" PRId32 "}",
             this->adc_->mic_gain(), ADC_GAIN_MIN_DB, ADC_GAIN_MAX_DB, this->mic_source_->get_gain_factor());
  } else {
    snprintf(msg, sizeof(msg), "{\"type\":\"gain\",\"db\":null,\"factor\":%" PRId32 "}",
             this->mic_source_->get_gain_factor());
  }
  this->send_text_(msg);
}

void OcabraRecorder::apply_saved_gain_() {
  nvs_handle_t handle;
  if (nvs_open(NVS_NAMESPACE, NVS_READONLY, &handle) != ESP_OK)
    return;
  const std::string db = nvs_string(handle, "gain_db");
  const std::string factor = nvs_string(handle, "gain_factor");
  nvs_close(handle);
  if (this->adc_ != nullptr && !db.empty())
    this->adc_->set_mic_gain(std::max(ADC_GAIN_MIN_DB, std::min(ADC_GAIN_MAX_DB, strtof(db.c_str(), nullptr))));
  if (!factor.empty())
    this->mic_source_->set_gain_factor(std::max<int32_t>(1, std::min<int32_t>(GAIN_FACTOR_MAX, atoi(factor.c_str()))));
}

void OcabraRecorder::save_gain_() {
  nvs_handle_t handle;
  if (nvs_open(NVS_NAMESPACE, NVS_READWRITE, &handle) != ESP_OK)
    return;
  char value[16];
  if (this->adc_ != nullptr) {
    snprintf(value, sizeof(value), "%.1f", this->adc_->mic_gain());
    nvs_set_str(handle, "gain_db", value);
  }
  snprintf(value, sizeof(value), "%" PRId32, this->mic_source_->get_gain_factor());
  nvs_set_str(handle, "gain_factor", value);
  nvs_commit(handle);
  nvs_close(handle);
}

void OcabraRecorder::send_text_(const std::string &text) {
  if (this->client_ != nullptr && this->connected_)
    esp_websocket_client_send_text(this->client_, text.c_str(), text.size(), pdMS_TO_TICKS(1000));
}

void OcabraRecorder::start_record_(const std::string &id, uint32_t ms) {
  this->record_id_ = id;
  this->ring_buffer_->reset();
  this->record_sent_ = 0;
  this->record_remaining_ = ms * BYTES_PER_MS;
  this->capturing_ = true;
  this->begin_capture_();
  ESP_LOGI(TAG, "Grabando %" PRIu32 " ms (%s)", ms, id.c_str());
}

static int nvs_int(nvs_handle_t handle, const char *key, int fallback) {
  const std::string value = nvs_string(handle, key);
  return value.empty() ? fallback : atoi(value.c_str());
}

void OcabraRecorder::apply_nvs_hardware_() {
  nvs_handle_t handle;
  if (nvs_open(NVS_NAMESPACE, NVS_READONLY, &handle) != ESP_OK)
    return;
  // Pines del micrófono (montajes con INMP441): se leen al arrancar el micro.
  if (this->i2s_bus_ != nullptr && this->i2s_mic_ != nullptr) {
    const int ws = nvs_int(handle, "pin_ws", -1);
    const int sck = nvs_int(handle, "pin_sck", -1);
    const int sd = nvs_int(handle, "pin_sd", -1);
    if (ws >= 0 && sck >= 0 && sd >= 0) {
      this->i2s_bus_->set_lrclk_pin(ws);
      this->i2s_bus_->set_bclk_pin(sck);
      this->i2s_mic_->set_din_pin(sd);
      ESP_LOGI(TAG, "Micrófono en WS=%d SCK=%d SD=%d", ws, sck, sd);
    }
    const std::string channel = nvs_string(handle, "mic_ch");
    if (channel == "left")
      this->i2s_mic_->set_std_slot_mask(I2S_STD_SLOT_LEFT);
    else if (channel == "right")
      this->i2s_mic_->set_std_slot_mask(I2S_STD_SLOT_RIGHT);
  }
  const std::string led = nvs_string(handle, "led_type");
  if (led == "none")
    this->led_type_ = 0;
  else if (led == "rgb")
    this->led_type_ = 1;
  else if (led == "gpio")
    this->led_type_ = 2;
  this->led_pin_ = nvs_int(handle, "led_pin", this->led_pin_);
  this->led_count_ = std::max(1, std::min(64, nvs_int(handle, "led_count", this->led_count_)));
  nvs_close(handle);
}

void OcabraRecorder::setup_led_() {
  if (this->led_type_ == 0 || this->led_pin_ < 0)
    return;
  if (this->led_type_ == 2) {
    gpio_reset_pin((gpio_num_t) this->led_pin_);
    gpio_set_direction((gpio_num_t) this->led_pin_, GPIO_MODE_OUTPUT);
    gpio_set_level((gpio_num_t) this->led_pin_, this->led_inverted_ ? 1 : 0);
    return;
  }
  led_strip_config_t strip{};
  strip.strip_gpio_num = this->led_pin_;
  strip.max_leds = this->led_count_;
  strip.led_model = LED_MODEL_WS2812;
  strip.color_component_format = this->led_grb_ ? LED_STRIP_COLOR_COMPONENT_FMT_GRB : LED_STRIP_COLOR_COMPONENT_FMT_RGB;
  led_strip_rmt_config_t rmt{};
  rmt.clk_src = RMT_CLK_SRC_DEFAULT;
  rmt.resolution_hz = 10 * 1000 * 1000;
  if (led_strip_new_rmt_device(&strip, &rmt, &this->strip_) != ESP_OK) {
    ESP_LOGW(TAG, "No se pudo iniciar el LED de estado en el GPIO%d", this->led_pin_);
    this->strip_ = nullptr;
    this->led_type_ = 0;
    return;
  }
  led_strip_clear(this->strip_);
}

void OcabraRecorder::flash_(uint32_t rgb, uint32_t ms) {
  this->flash_rgb_ = rgb;
  this->flash_until_ms_ = millis() + ms;
}

void OcabraRecorder::set_led_rgb_(uint8_t r, uint8_t g, uint8_t b, uint16_t lit) {
  if (this->led_type_ == 2) {
    const bool on = (r | g | b) != 0;
    gpio_set_level((gpio_num_t) this->led_pin_, on != this->led_inverted_ ? 1 : 0);
    return;
  }
  if (this->strip_ == nullptr)
    return;
  for (uint16_t i = 0; i < this->led_count_; i++) {
    if (i < lit)
      led_strip_set_pixel(this->strip_, i, r, g, b);
    else
      led_strip_set_pixel(this->strip_, i, 0, 0, 0);
  }
  led_strip_refresh(this->strip_);
}

/// Código de luces, igual en todas las placas (ver docs/tasks/wakeword-training-plan.md).
void OcabraRecorder::update_led_(uint32_t now) {
  if (this->led_type_ == 0)
    return;
  const uint16_t all = this->led_count_;
  auto scale = [](uint32_t v) { return static_cast<uint8_t>(v * LED_MAX / 255); };
  if (now < this->flash_until_ms_) {
    this->set_led_rgb_(scale((this->flash_rgb_ >> 16) & 0xFF), scale((this->flash_rgb_ >> 8) & 0xFF),
                       scale(this->flash_rgb_ & 0xFF), all);
    return;
  }
  if (this->countdown_left_ > 0) {  // entre destellos de la cuenta atrás
    this->set_led_rgb_(0, 0, 0, all);
    return;
  }
  const bool blink_slow = (now / 1000) % 2 == 0;
  const bool blink_fast = (now / 250) % 2 == 0;
  // Respiración para «conectando»: 0–1 en 2 s.
  const float phase = static_cast<float>(now % 2000) / 2000.0f;
  const float breath = phase < 0.5f ? phase * 2.0f : (1.0f - phase) * 2.0f;
  switch (this->status_code()) {
    case 0:  // sin configurar: morado parpadeando
      this->set_led_rgb_(blink_slow ? scale(160) : 0, 0, blink_slow ? scale(200) : 0, all);
      break;
    case 1:  // sin WiFi: rojo lento
      this->set_led_rgb_(blink_slow ? scale(255) : 0, 0, 0, all);
      break;
    case 2:  // conectando con oCabra: ámbar respirando (parpadeo rápido en un LED simple)
      if (this->led_type_ == 2)
        this->set_led_rgb_(blink_fast ? 255 : 0, 0, 0, all);
      else
        this->set_led_rgb_(scale(255 * breath), scale(120 * breath), 0, all);
      break;
    case 4:  // grabando: rojo fijo
      this->set_led_rgb_(scale(255), 0, 0, all);
      break;
    default: {  // conectada
      if ((this->monitor_ || this->always_listen_) && this->led_type_ == 1) {
        // Vúmetro: en un anillo, LEDs encendidos; en un LED solo, la intensidad.
        float frac = (this->last_level_dbfs_ + 60.0f) / 60.0f;
        frac = std::max(0.0f, std::min(1.0f, frac));
        const uint8_t g = scale(255);
        const uint8_t r = frac > 0.8f ? scale(255) : frac > 0.55f ? scale(180) : 0;
        if (all > 1) {
          this->set_led_rgb_(r, g, 0, std::max<uint16_t>(1, static_cast<uint16_t>(frac * all + 0.5f)));
        } else {
          const float k = 0.15f + 0.85f * frac;
          this->set_led_rgb_(static_cast<uint8_t>(r * k), static_cast<uint8_t>(g * k), 0, 1);
        }
      } else {
        this->set_led_rgb_(0, scale(40), 0, all);  // verde tenue
      }
      break;
    }
  }
}

uint8_t OcabraRecorder::status_code() const {
  if (this->url_.empty() || this->token_.empty())
    return 0;
  if (!wifi::global_wifi_component->is_connected())
    return 1;
  if (!this->connected_)
    return 2;
  if (this->capturing_)
    return 4;
  return 3;
}

const char *OcabraRecorder::status_text() const {
  switch (this->status_code()) {
    case 0:
      return "Sin configurar";
    case 1:
      return "Sin WiFi";
    case 2:
      return "Conectando con oCabra";
    case 4:
      return "Grabando";
    default:
      return "Conectada a oCabra";
  }
}

void OcabraRecorder::dump_config() {
  ESP_LOGCONFIG(TAG,
                "oCabra recorder:\n"
                "  Placa: %s\n"
                "  Firmware: %s\n"
                "  URL: %s\n"
                "  Token: %s",
                this->board_.c_str(), FIRMWARE_VERSION, this->url_.empty() ? "(sin configurar)" : this->url_.c_str(),
                this->token_.empty() ? "(sin configurar)" : "configurado");
}

}  // namespace esphome::ocabra_recorder

#endif  // USE_ESP32
