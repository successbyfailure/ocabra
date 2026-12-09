"""Grabadora de oCabra: envía el micrófono de la placa a oCabra por WebSocket.

Sirve para grabar las muestras de una palabra de activación con el mismo
micrófono que luego la escuchará. La URL, el token y, si se dan, el WiFi se
leen de la partición NVS (espacio ``ocabra``) que oCabra genera al instalar
el firmware desde el navegador; ``url`` y ``token`` en el YAML solo sirven
para pruebas.
"""

import esphome.codegen as cg
from esphome.components import audio_adc, binary_sensor, esp32, i2s_audio, microphone
from esphome.components.i2s_audio.microphone import I2SAudioMicrophone
import esphome.config_validation as cv
from esphome.const import CONF_ID, CONF_MICROPHONE

CODEOWNERS = ["@ocabra"]
DEPENDENCIES = ["microphone", "wifi", "esp32"]
AUTO_LOAD = ["audio_adc", "json", "ring_buffer"]

CONF_URL = "url"
CONF_TOKEN = "token"
CONF_BOARD = "board"
CONF_ALWAYS_LISTEN = "always_listen"
CONF_AUDIO_ADC = "audio_adc"
CONF_STATUS_LED = "status_led"
CONF_BUTTON = "button"
CONF_NVS_PINS = "nvs_pins"
CONF_I2S_BUS = "i2s_bus"
CONF_I2S_MICROPHONE = "i2s_microphone"
CONF_TYPE = "type"
CONF_PIN = "pin"
CONF_COUNT = "count"
CONF_ORDER = "order"
CONF_INVERTED = "inverted"

LED_TYPES = {"none": 0, "rgb": 1, "gpio": 2}

STATUS_LED_SCHEMA = cv.Schema(
    {
        cv.Required(CONF_TYPE): cv.one_of(*LED_TYPES, lower=True),
        cv.Optional(CONF_PIN, default=-1): cv.int_range(min=-1, max=48),
        cv.Optional(CONF_COUNT, default=1): cv.int_range(min=1, max=64),
        cv.Optional(CONF_ORDER, default="grb"): cv.one_of("grb", "rgb", lower=True),
        cv.Optional(CONF_INVERTED, default=False): cv.boolean,
    }
)

ocabra_recorder_ns = cg.esphome_ns.namespace("ocabra_recorder")
OcabraRecorder = ocabra_recorder_ns.class_("OcabraRecorder", cg.Component)

CONFIG_SCHEMA = cv.Schema(
    {
        cv.GenerateID(): cv.declare_id(OcabraRecorder),
        cv.Optional(CONF_MICROPHONE, default={}): microphone.microphone_source_schema(
            min_bits_per_sample=16, max_bits_per_sample=16, min_channels=1, max_channels=1
        ),
        cv.Required(CONF_BOARD): cv.string_strict,
        cv.Optional(CONF_URL, default=""): cv.string,
        cv.Optional(CONF_TOKEN, default=""): cv.string,
        cv.Optional(CONF_ALWAYS_LISTEN, default=False): cv.boolean,
        # Conversor con ganancia analógica (ES7210 en la BOX-3 y la Waveshare):
        # oCabra la cambia en marcha para calibrar el micrófono.
        cv.Optional(CONF_AUDIO_ADC): cv.use_id(audio_adc.AudioAdc),
        # LED de estado (código de luces común a todas las placas); la NVS
        # (led_type, led_pin, led_count) lo puede cambiar en montajes propios.
        cv.Optional(CONF_STATUS_LED, default={"type": "none"}): STATUS_LED_SCHEMA,
        # Pulsarlo pide a oCabra grabar una toma.
        cv.Optional(CONF_BUTTON): cv.use_id(binary_sensor.BinarySensor),
        # Montajes con INMP441: los pines del micrófono salen de la NVS.
        cv.Optional(CONF_NVS_PINS): cv.Schema(
            {
                cv.Required(CONF_I2S_BUS): cv.use_id(i2s_audio.I2SAudioComponent),
                cv.Required(CONF_I2S_MICROPHONE): cv.use_id(I2SAudioMicrophone),
            }
        ),
    }
).extend(cv.COMPONENT_SCHEMA)


FINAL_VALIDATE_SCHEMA = cv.Schema(
    {
        cv.Optional(CONF_MICROPHONE): microphone.final_validate_microphone_source_schema(
            "ocabra_recorder", sample_rate=16000
        ),
    },
    extra=cv.ALLOW_EXTRA,
)


async def to_code(config):
    var = cg.new_Pvariable(config[CONF_ID])
    await cg.register_component(var, config)
    mic_source = await microphone.microphone_source_to_code(config[CONF_MICROPHONE])
    cg.add(var.set_microphone_source(mic_source))
    cg.add(var.set_board(config[CONF_BOARD]))
    cg.add(var.set_default_url(config[CONF_URL]))
    cg.add(var.set_default_token(config[CONF_TOKEN]))
    cg.add(var.set_always_listen(config[CONF_ALWAYS_LISTEN]))
    led = config[CONF_STATUS_LED]
    cg.add(
        var.set_status_led(
            LED_TYPES[led[CONF_TYPE]], led[CONF_PIN], led[CONF_COUNT], led[CONF_ORDER] == "grb", led[CONF_INVERTED]
        )
    )
    if CONF_BUTTON in config:
        cg.add(var.set_button(await cg.get_variable(config[CONF_BUTTON])))
    if CONF_NVS_PINS in config:
        pins = config[CONF_NVS_PINS]
        cg.add(
            var.set_nvs_pins(
                await cg.get_variable(pins[CONF_I2S_BUS]), await cg.get_variable(pins[CONF_I2S_MICROPHONE])
            )
        )
    esp32.add_idf_component(name="espressif/led_strip", ref="3.0.1")
    if CONF_AUDIO_ADC in config:
        adc = await cg.get_variable(config[CONF_AUDIO_ADC])
        cg.add(var.set_audio_adc(adc))
    esp32.add_idf_component(name="espressif/esp_websocket_client", ref="1.4.0")
