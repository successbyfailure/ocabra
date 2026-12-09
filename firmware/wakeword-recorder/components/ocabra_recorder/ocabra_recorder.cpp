#include "ocabra_recorder.h"

#ifdef USE_ESP32

#include "esphome/components/json/json_util.h"
#include "esphome/components/wifi/wifi_component.h"
#include "esphome/core/hal.h"
#include "esphome/core/helpers.h"
#include "esphome/core/log.h"

#include <esp_crt_bundle.h>
#include <nvs.h>

#include <cinttypes>
#include <cmath>
#include <cstdlib>

namespace esphome::ocabra_recorder {

static const char *const TAG = "ocabra_recorder";
static const char *const FIRMWARE_VERSION = "0.2.0";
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
      this->record_id_ = root["id"] | "";
      this->ring_buffer_->reset();
      this->record_sent_ = 0;
      this->record_remaining_ = ms * BYTES_PER_MS;
      this->capturing_ = true;
      this->begin_capture_();
      ESP_LOGI(TAG, "Grabando %" PRIu32 " ms (%s)", ms, this->record_id_.c_str());
    } else if (type == "stop") {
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
