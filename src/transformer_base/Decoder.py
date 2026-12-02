import numpy
import json

from ..net_base import Layer
from .LNorm import LayerNorm

class Decoder:
    def __init__(self, layers):
        self.layers = layers

    # masked attention ->