"""Reader Check (CNN + CTC). Owner: Huzaifa. Spec: SRS 4.5, 6.1, 9.1.

TODO (M1-T6):
- CNN reduces [B,1,32,128] to 32 time steps, Conv1d layers to 27 classes
  (0 = blank, 1..26 = a..z), then log_softmax.
- Output log-probs [32,B,27] (T,B,C) and input lengths [B].
- reader_loss uses nn.CTCLoss(blank=0, zero_infinity=True).
- After training: eval(), requires_grad_(False), gradients must still flow
  to the input image.
"""


class Reader:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("M1-T6")


def reader_loss(images, ids, lengths):
    raise NotImplementedError("M1-T6")
