"""Isolated decoder-axis leverage shrinkage, using the existing augmented QR."""

from dataclasses import replace
from math import sqrt
from unittest.mock import patch

import torch
from torch.autograd.function import once_differentiable


def cuda_event(tensor):
    if not tensor.is_cuda:
        return None
    event=torch.cuda.Event(enable_timing=True)
    event.record()
    return event


class RidgeLeverage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, support, query, factor, timing):
        # support and query are centered and scaled by sqrt(n). The existing
        # QR factor satisfies R^T R = support^T support + lambda I.
        points=torch.cat((support,query),dim=1)
        white=torch.linalg.solve_triangular(factor.mT,points.mT,upper=False)
        ctx.save_for_backward(support,factor,white)
        ctx.timing=timing
        return white.square().sum(dim=-2)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        support,factor,white=ctx.saved_tensors
        timing=ctx.timing
        if timing is not None:
            timing["leverage_backward_start"]=cuda_event(support)
        u=torch.linalg.solve_triangular(factor,white,upper=True)
        weighted_u=u*gradient.unsqueeze(-2)
        direct=2.0*weighted_u.mT
        # The factor is a numerical cache. This term differentiates the
        # underlying regularized Gram with respect to the fit rows.
        support_gradient=direct[:,:support.shape[1]]-2.0*(support @ (weighted_u @ u.mT))
        query_gradient=direct[:,support.shape[1]:]
        if timing is not None:
            timing["leverage_backward_end"]=cuda_event(support)
        return support_gradient,query_gradient,None,None


def shrink(base, fit_x, fit_y, query_x, target, factor, timing=None):
    active=target.direction.ne(0).nonzero().flatten()
    if active.numel()==0:
        raise ValueError("numeric decoder has an empty projection axis")
    support=fit_x.index_select(-1,active)
    query=query_x.index_select(-1,active)
    center=support.mean(0)
    n=len(support)
    scale=sqrt(n)
    h=(support-center).permute(2,0,1)/scale
    x=(query-center).permute(2,0,1)/scale
    ridge_factor=factor.index_select(0,active)
    values=RidgeLeverage.apply(h,x,ridge_factor,timing)
    largest=values[:,:n].amax(dim=1,keepdim=True)
    query_lev=values[:,n:]
    nondegenerate=largest>0.
    ratio=query_lev/torch.where(nondegenerate,largest,torch.ones_like(largest))
    # If a fitted coordinate is constant, leave a zero-leverage Query in
    # place and give a positive-leverage Query the limiting zero gain.
    degenerate=torch.where(query_lev>0.,float("inf"),0.)
    rho=torch.where(nondegenerate,ratio,degenerate).amax(dim=0)
    gain=rho.clamp_min(1.).rsqrt()
    z=target.coordinate(base)
    y_mean=target.coordinate(fit_y.mean(0))
    shift=(gain-1.)*(z-y_mean)
    return base+shift.unsqueeze(-1)*target.direction, rho, gain, z, y_mean


class QueryShrinkage:
    """Applies the candidate to a single model instance in the serial experiment."""

    def __init__(self, model, audit=True):
        from . import ridge

        self.records=[]
        original_forward=model.forward
        original_fit=ridge.fit_augmented_qr
        original_chunk=ridge._qr_chunk

        def forward(table, y_fit, y_reference, target_column, *, ridge_generator=None):
            if target_column.kind!="numeric":
                return original_forward(table,y_fit,y_reference,target_column,ridge_generator=ridge_generator)
            factors=[]
            fitted=[]

            def capture_chunk(x,y,scale,penalty):
                slopes,r=original_chunk(x,y,scale,penalty)
                factors.append(r)
                return slopes,r

            def capture_fit(x,y,strength):
                fitted.append((x,y))
                with patch.object(ridge,"_qr_chunk",capture_chunk):
                    return original_fit(x,y,strength)

            with patch.object(ridge,"fit_augmented_qr",capture_fit):
                prediction=original_forward(table,y_fit,y_reference,target_column,ridge_generator=ridge_generator)
            fit_x,fit_y=fitted[0]
            assert len(fitted)==1 and len(factors)>0
            assert len(fit_x)==len(fit_y)==prediction.ridge_fit_rows
            timing={} if audit else None
            if timing is not None:
                timing["leverage_forward_start"]=cuda_event(fit_x)
            factor=factors[0] if len(factors)==1 else torch.cat(factors)
            assert factor.shape[0]==fit_x.shape[-1]
            query=prediction.carriers.readout[table.context_rows:]
            base,rho,gain,z,center=shrink(prediction.base,fit_x,fit_y,query,prediction.target,factor,timing)
            if timing is not None:
                timing["leverage_forward_end"]=cuda_event(fit_x)
                self.records.append({"rho":rho.detach(),"gain":gain.detach(),"z_original":z.detach(),
                                     "z_shrunk":(center+gain*(z-center)).detach(),
                                     "timing":timing,"original_qr_api_calls":len(factors),
                                     "fit_rows":len(fit_x),"features":fit_x.shape[1]})
            return replace(prediction,base=base)

        model.forward=forward

    def summarize(self):
        result=[]
        for record in self.records:
            rho=record["rho"].float()
            gain=record["gain"].float()
            timing=record["timing"]
            milliseconds={}
            for part in ("forward","backward"):
                a,b=(timing.get(f"leverage_{part}_{edge}") for edge in ("start","end"))
                if a is not None and b is not None:
                    b.synchronize()
                    milliseconds[part]=a.elapsed_time(b)
            finite=rho[rho.isfinite()]
            result.append({
                "query_rows":rho.numel(),"shrink_fraction":float((gain<1.).float().mean()),
                "rho_finite_p50_p90_p99":finite.quantile(torch.tensor([.5,.9,.99],device=rho.device)).cpu().tolist()
                    if finite.numel() else [],
                "rho_finite_max":float(finite.max()) if finite.numel() else None,
                "rho_nonfinite":int((~rho.isfinite()).sum()),
                "gain_min":float(gain.min()),"gain_finite":bool(gain.isfinite().all()),
                "pre_shrink_max_abs_z":float(record["z_original"].abs().max()),
                "post_shrink_max_abs_z":float(record["z_shrunk"].abs().max()),
                "original_qr_api_calls":record["original_qr_api_calls"],"new_qr_api_calls":0,
                "fit_rows":record["fit_rows"],"features":record["features"],"added_cuda_ms":milliseconds,
            })
        return result
