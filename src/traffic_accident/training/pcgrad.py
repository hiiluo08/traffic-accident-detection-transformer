"""PCGrad gradient surgery for two grouped multitask losses."""

from __future__ import annotations

import torch


def apply_pcgrad_for_two_tasks(optimizer, loss_A, loss_B, model, scaler) -> None:
    scaler.scale(loss_A).backward(retain_graph=True)
    grad_A = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
    optimizer.zero_grad(set_to_none=True)

    scaler.scale(loss_B).backward()
    grad_B = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
    optimizer.zero_grad(set_to_none=True)

    dot_product = torch.tensor(0.0, device=next(model.parameters()).device)
    norm_A_sq = torch.tensor(0.0, device=dot_product.device)
    norm_B_sq = torch.tensor(0.0, device=dot_product.device)
    for gA, gB in zip(grad_A, grad_B):
        if gA is not None and gB is not None:
            dot_product = dot_product + torch.sum(gA * gB)
            norm_A_sq = norm_A_sq + torch.sum(gA ** 2)
            norm_B_sq = norm_B_sq + torch.sum(gB ** 2)

    for p, gA, gB in zip(model.parameters(), grad_A, grad_B):
        if gA is not None and gB is not None:
            if dot_product < 0:
                proj_A = gA - (dot_product / (norm_B_sq + 1e-8)) * gB
                proj_B = gB - (dot_product / (norm_A_sq + 1e-8)) * gA
                p.grad = proj_A + proj_B
            else:
                p.grad = gA + gB
        elif gA is not None:
            p.grad = gA
        elif gB is not None:
            p.grad = gB

    scaler.step(optimizer)
    scaler.update()
