"""Grabadora de oCabra: envía el micrófono de la placa a oCabra por WebSocket.

Sirve para grabar las muestras de una palabra de activación con el mismo
micrófono que luego la escuchará. La URL, el token y, si se dan, el WiFi se
leen de la partición NVS (espacio ``ocabra``) que oCabra genera al instalar
el firmware desde el navegador; ``url`` y ``token`` en el YAML solo sirven
para pruebas.
"""

import esphome.codegen as cg
from esphome.components import esp32, microphone
import esphome.config_validation as cv
from esphome.const import CONF_ID, CONF_MICROPHONE

CODEOWNERS = ["@ocabra"]
DEPENDENCIES = ["microphone", "wifi", "esp32"]
AUTO_LOAD = ["json", "ring_buffer"]

CONF_URL = "url"
CONF_TOKEN = "token"
CONF_BOARD = "board"
CONF_ALWAYS_LISTEN = "always_listen"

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
    esp32.add_idf_component(name="espressif/esp_websocket_client", ref="1.4.0")
