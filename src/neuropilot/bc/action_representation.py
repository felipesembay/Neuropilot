"""BC-01 loss-space contract. Public inference always returns calibrated commands."""
from enum import StrEnum

import torch


V3_DIGEST = "831423ba800279435d8a3ef1dec2aa1ad0662e6175199473308ab9bb8191767d"


class ActionRepresentation(StrEnum):
    PHYSICAL = "physical_sigmoid"
    SCALE = "normalized_sigmoid"
    TANH = "normalized_tanh"

    def encode(self, physical: torch.Tensor) -> torch.Tensor:
        if self == self.PHYSICAL:
            return physical
        return torch.cat((2 * physical[..., :1] - 1, physical[..., 1:]), dim=-1)

    def decode(self, represented: torch.Tensor) -> torch.Tensor:
        if self == self.PHYSICAL:
            return represented
        return torch.cat(((represented[..., :1] + 1) / 2, represented[..., 1:]), dim=-1)

    def activate(self, logits: torch.Tensor) -> torch.Tensor:
        if self != self.PHYSICAL:
            logits = logits.float()  # affine throttle transforms and loss in FP32 under AMP
        if self == self.TANH:
            return logits.tanh()
        physical = torch.cat((logits[..., :1].sigmoid(), logits[..., 1:].tanh()), dim=-1)
        return self.encode(physical)

    def metadata(self) -> dict[str, str]:
        return dict(representation=self.value,
                    throttle_activation="tanh" if self == self.TANH else "sigmoid",
                    other_activations="tanh", public_output="physical",
                    throttle_encode="identity" if self == self.PHYSICAL else "2*x-1",
                    throttle_decode="identity" if self == self.PHYSICAL else "(x+1)/2")
