from .heterosleepnet import HeteroSleepNet
from .deepsleepnet import DeepSleepNet
from .seqsleepnet import SeqSleepNet
from .sleeptransformer import SleepTransformer
from .multichannel_sleepnet import MultiChannelSleepNet
from .cimsleepnet import CIMSleepNet
from .sleepdg import SleepDG
from .usleep import USleep

def build_model(name, params):
    name = name.lower()
    table = {
        "heterosleepnet": HeteroSleepNet,
        "deepsleepnet": DeepSleepNet,
        "seqsleepnet": SeqSleepNet,
        "sleeptransformer": SleepTransformer,
        "multichannel_sleepnet": MultiChannelSleepNet,
        "cimsleepnet": CIMSleepNet,
        "sleepdg": SleepDG,
        "usleep": USleep,
    }
    if name not in table:
        raise ValueError(f"Unknown model: {name}")
    return table[name](**params)
