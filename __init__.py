"""
Copyright (c) 2026 Quentin Lengele
"""

from .nodes import QFXPBRGenerator, QFXPBRGeneratorAdvanced, QFXTiledPreview

NODE_CLASS_MAPPINGS = {
    "QFXPBRGenerator": QFXPBRGenerator,
    "QFXPBRGeneratorAdvanced": QFXPBRGeneratorAdvanced,
    "QFXTiledPreview": QFXTiledPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QFXPBRGenerator": "PBR Generator",
    "QFXPBRGeneratorAdvanced": "PBR Generator (Advanced)",
    "QFXTiledPreview": "Preview Tiles",
}

# WEB_DIRECTORY = "./js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
