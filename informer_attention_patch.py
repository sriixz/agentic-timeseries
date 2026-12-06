import torch
from neuralforecast.models.informer import ProbAttention


def corrected_prob_QK(self, Q, K, sample_k, n_top):

    B, H, L_K, E = K.shape
    _, _, L_Q, _ = Q.shape

    K_expand = K.unsqueeze(-3).expand(
        B, H, L_Q, L_K, E
    )

    index_sample = torch.randint(
        L_K, (L_Q, sample_k)
    )

    K_sample = K_expand[
        :, :,
        torch.arange(L_Q).unsqueeze(1),
        index_sample,
        :
    ]

    # Preserve batch and attention-head dimensions.
    Q_K_sample = torch.matmul(
        Q.unsqueeze(-2),
        K_sample.transpose(-2, -1)
    ).squeeze(-2)

    M = (
        Q_K_sample.max(-1)[0]
        - torch.div(Q_K_sample.sum(-1), L_K)
    )

    M_top = M.topk(n_top, sorted=False)[1]

    Q_reduce = Q[
        torch.arange(B)[:, None, None],
        torch.arange(H)[None, :, None],
        M_top,
        :
    ]

    Q_K = torch.matmul(
        Q_reduce,
        K.transpose(-2, -1)
    )

    return Q_K, M_top


def apply_patch():

    ProbAttention._prob_QK = corrected_prob_QK

    print(
        "Applied isolated Informer ProbAttention "
        "dimension-preserving correction.",
        flush=True,
    )
