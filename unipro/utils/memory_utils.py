import math
import torch
from typing import Optional, Union, Tuple


        


            

            

        
        


def do_softmax(
        similarity: torch.Tensor,
        top_k: Optional[int] = None,
        inplace: bool = False,
        return_usage: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    if top_k is not None:
        values, indices = torch.topk(similarity, k=top_k, dim=1)

        x_exp = values.exp_()
        x_exp /= torch.sum(x_exp, dim=1, keepdim=True)
        if inplace:
            similarity.zero_().scatter_(1, indices, x_exp)
            affinity = similarity
        else:
            affinity = torch.zeros_like(similarity).scatter_(1, indices, x_exp)
    else:
        maxes = torch.max(similarity, dim=1, keepdim=True)[0]
        x_exp = torch.exp(similarity - maxes)
        x_exp_sum = torch.sum(x_exp, dim=1, keepdim=True)
        affinity = x_exp / x_exp_sum
        indices = None

    if return_usage:
        return affinity, affinity.sum(dim=2)

    return affinity

def get_similarity(mk: torch.Tensor,
                   qk: torch.Tensor,
                   add_batch_dim: bool = False,
                   rank: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    if add_batch_dim:
        mk = mk.unsqueeze(0)
        qk = qk.unsqueeze(0)

    CK = mk.shape[1]
    mk = mk.flatten(start_dim=2)
    qk = qk.flatten(start_dim=2)

    a_sq = mk.pow(2).sum(1).unsqueeze(2)
    two_ab = 2 * (mk.transpose(1, 2) @ qk)
    similarity = (-a_sq + two_ab)
    similarity = similarity / math.sqrt(CK)
    if not rank:
        return similarity
    else:
        B, T_HW, HW = similarity.shape
        T = T_HW // (HW)
        rank_sim = similarity.view(B, T, HW, HW)

        frame_sim = rank_sim.mean(dim=(2, 3))
        best_match_idx = frame_sim.argmax(dim=1)
        return similarity, best_match_idx


def get_affinity(mk: torch.Tensor, qk: torch.Tensor) -> torch.Tensor:
    mk = mk.transpose(1, 2)
    similarity = get_similarity(mk, qk)
    affinity = do_softmax(similarity)
    return affinity


def readout(affinity: torch.Tensor, mv: torch.Tensor) -> torch.Tensor:
    mv = mv.transpose(1, 2).contiguous()
    B, CV, R, H, W = mv.shape
    mo = mv.view(B, CV, R * H * W)
    mem = torch.bmm(mo, affinity)
    mem = mem.view(B, CV, H, W)
    return mem
