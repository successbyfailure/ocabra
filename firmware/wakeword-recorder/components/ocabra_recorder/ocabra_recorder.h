#pragma once

#ifdef USE_ESP32

#include "esphome/components/audio_adc/audio_adc.h"
#include "esphome/components/i2s_audio/i2s_audio.h"
#include "esphome/components/i2s_audio/microphone/i2s_audio_microphone.h"
#include "esphome/components/microphone/microphone_source.h"
#ifdef USE_BINARY_SENSOR
#include "esphome/components/binary_sensor/binary_sensor.h"
#endif

#include <led_strip.h>
#include "esphome/components/ring_buffer/ring_buffer.h"
#include "esphome/core/component.h"

#include <esp_websocket_client.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace esphome::ocabra_recorder {

/// Envía el micrófono de la placa a oCabra por WebSocket cuando oCabra lo pide.
///
/// Protocolo (texto JSON salvo el audio):
///   placa → oCabra: {"type":"hello", board, fw, mac, sample_rate, bits, channels}
///   oCabra → placa: {"type":"record","id":..,"ms":..} | {"type":"stop"} |
///                   {"type":"monitor","on":bool}
///   placa → oCabra: tramas binarias PCM 16 bits LE, mono, 16 kHz (solo grabando);
///                   {"type":"recorded","id":..,"bytes":..} al terminar;
///                   {"type":"level","dbfs":..} cada 250 ms con el monitor activo.
class OcabraRecorder : public Component {
 public:
  void setup() override;
  void loop() override;
  void dump_config() override;
  float get_setup_priority() const override { return setup_priority::AFTER_WIFI; }

  void set_microphone_source(microphone::MicrophoneSource *source) { this->mic_source_ = source; }
  void set_board(const std::string &board) { this->board_ = board; }
  void set_default_url(const std::string &url) { this->url_ = url; }
  void set_default_token(const std::string &token) { this->token_ = token; }
  /// Micrófono siempre encendido (placas con pantalla: el vúmetro se mueve
  /// aunque nadie esté grabando). El audio solo se envía cuando oCabra lo pide.
  void set_always_listen(bool on) { this->always_listen_ = on; }
  void set_audio_adc(audio_adc::AudioAdc *adc) { this->adc_ = adc; }
  /// type: 0 ninguno, 1 RGB direccionable (WS2812/SK6812), 2 LED simple.
  void set_status_led(uint8_t type, int pin, uint16_t count, bool grb, bool inverted) {
    this->led_type_ = type;
    this->led_pin_ = pin;
    this->led_count_ = count;
    this->led_grb_ = grb;
    this->led_inverted_ = inverted;
  }
#ifdef USE_BINARY_SENSOR
  void set_button(binary_sensor::BinarySensor *button) { this->button_ = button; }
#endif
  void set_nvs_pins(i2s_audio::I2SAudioComponent *bus, i2s_audio::I2SAudioMicrophone *mic) {
    this->i2s_bus_ = bus;
    this->i2s_mic_ = mic;
  }

  /// Para la pantalla: 0 sin configurar, 1 sin WiFi, 2 conectando, 3 conectada, 4 grabando.
  uint8_t status_code() const;
  const char *status_text() const;
  /// Último nivel del micrófono en dBFS (-120 si no hay).
  float level_dbfs() const { return this->last_level_dbfs_; }

 protected:
  void load_nvs_();
  void start_client_();
  void handle_message_(const std::string &text);
  void begin_capture_();
  void end_capture_();
  void send_hello_();
  void send_gain_();
  void start_record_(const std::string &id, uint32_t ms);
  void apply_nvs_hardware_();
  void setup_led_();
  void update_led_(uint32_t now);
  void set_led_rgb_(uint8_t r, uint8_t g, uint8_t b, uint16_t lit);
  void flash_(uint32_t rgb, uint32_t ms);
  void apply_saved_gain_();
  void save_gain_();
  void send_text_(const std::string &text);
  static void event_handler_(void *arg, esp_event_base_t base, int32_t event_id, void *event_data);

  microphone::MicrophoneSource *mic_source_{nullptr};
  audio_adc::AudioAdc *adc_{nullptr};
  i2s_audio::I2SAudioComponent *i2s_bus_{nullptr};
  i2s_audio::I2SAudioMicrophone *i2s_mic_{nullptr};
#ifdef USE_BINARY_SENSOR
  binary_sensor::BinarySensor *button_{nullptr};
#endif
  std::atomic<bool> button_pressed_{false};

  // LED de estado.
  uint8_t led_type_{0};
  int led_pin_{-1};
  uint16_t led_count_{1};
  bool led_grb_{true};
  bool led_inverted_{false};
  led_strip_handle_t strip_{nullptr};
  uint32_t last_led_ms_{0};
  uint32_t flash_until_ms_{0};
  uint32_t flash_rgb_{0};

  // Cuenta atrás de la placa antes de grabar (destellos blancos).
  uint8_t countdown_left_{0};
  uint32_t countdown_next_ms_{0};
  std::string pending_id_;
  uint32_t pending_ms_{0};
  std::unique_ptr<ring_buffer::RingBuffer> ring_buffer_;
  esp_websocket_client_handle_t client_{nullptr};

  std::string board_;
  std::string url_;
  std::string token_;
  std::string auth_header_;

  // Mensajes de texto que llegan en la tarea del WebSocket; se tratan en loop().
  std::mutex inbox_mutex_;
  std::vector<std::string> inbox_;
  std::string partial_;
  std::atomic<bool> connected_{false};
  std::atomic<bool> hello_pending_{false};
  // El servidor cerró la conexión limpiamente (reinicio de oCabra): el cliente
  // de ESP-IDF no reintenta solo en ese caso, se rearranca desde loop().
  std::atomic<bool> closed_by_server_{false};
  uint32_t closed_at_ms_{0};

  // Grabación en curso (solo se tocan desde loop()).
  std::string record_id_;
  size_t record_remaining_{0};
  std::atomic<bool> capturing_{false};  // la tarea del micrófono escribe en el búfer
  size_t record_sent_{0};
  bool monitor_{false};
  bool mic_running_{false};

  // Nivel del micrófono (lo escribe la tarea del micrófono).
  std::atomic<uint64_t> level_sum_sq_{0};
  std::atomic<uint32_t> level_samples_{0};
  uint32_t last_level_ms_{0};
  uint32_t last_level_sent_ms_{0};
  float last_level_dbfs_{-120.0f};
  bool always_listen_{false};
};

}  // namespace esphome::ocabra_recorder

#endif  // USE_ESP32
