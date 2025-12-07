"""
Audio Processing Modules

Provides:
- Psychoacoustic masking based on ISO/IEC 11172-3
- Physical world simulation (RIR, noise, hardware effects)
- Audio transformations for EoT
"""

from .psychoacoustic import PsychoacousticMasker
from .physical_sim import PhysicalSimulator
from .transforms import AudioTransforms

__all__ = [
    'PsychoacousticMasker',
    'PhysicalSimulator',
    'AudioTransforms',
]
