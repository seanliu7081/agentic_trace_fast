"""Standalone GPU geometry evidence. Run with PYTHONPATH=src on one assigned CUDA device."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import statistics
import time

import numpy as np
from scipy import ndimage
import torch

from atrace.perception import SceneMap, NearField
from atrace.v3_turbo_gpu_near import GPUNearField
from traceplan.gpu_edt import edt_tensor
from traceplan.scene import warm_gpu_geometry

ROOT = Path(__file__).resolve().parents[2]
D = "cuda:0"


def timed(f):
    start = time.perf_counter()
    value = f()
    torch.cuda.synchronize()
    return (time.perf_counter()-start)*1000, value


def median_ms(f, n=7):
    return statistics.median(timed(f)[0] for _ in range(n))


result = {"physical_gpu": 6, "device": torch.cuda.get_device_name(), "torch":torch.__version__,
          "cache_setup":"Fresh dedicated Numba/Triton directories at process start. Cold warmup includes CUDA context and JIT, repeated warmup uses the same process."}
result["cold_warmup_ms"] = timed(lambda: warm_gpu_geometry(D))[0]
result["repeated_warmup_ms"] = timed(lambda: warm_gpu_geometry(D))[0]
spec = importlib.util.spec_from_file_location("geometry_gate",ROOT/"tests/test_turbo_gpu_geometry.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

# Record actual comparisons in the same checker test that enforces the gate.
comparisons = []
query = GPUNearField.query
check = np.testing.assert_allclose
last = {}


def measured(self, owner, points, *args, **kw):
    before = self.tie_rows
    output = query(self,owner,points,*args,**kw)
    last.update({"n":len(points), "entry":"point_clearance" if kw.get("lookup") else "distance",
                 "tie_rows":int(self.tie_rows-before)})
    return output


def record(actual, expected, *args, **kw):
    check(actual,expected,*args,**kw)
    comparisons.append({**last,"max_abs_err_m":float(np.max(np.abs(actual-expected)))})


GPUNearField.query = measured
np.testing.assert_allclose = record
try:
    gate.test_gpu_checker_filters_boundaries_and_batch_sizes()
    normal = list(comparisons)
    comparisons.clear()
    gate.test_sixth_neighbour_tie_with_unequal_cube_distances()
    adversarial = list(comparisons)
finally:
    GPUNearField.query = query
    np.testing.assert_allclose = check

options = [["",False,False,True],["2",False,False,False],["",True,True,False],["2",True,True,True]]
for i,row in enumerate(normal):
    ex,ignored,free,unknown=options[i//10]
    row.update(exclude=[2] if ex else [],ignore_box=ignored,free_near=free,unknown=unknown,
               avoid_boxes=(row["entry"]=="point_clearance"))
result["filter_equivalence"]={"shape":[48,35,36],"query_distribution":"uniform inside/outside; exact voxel faces and both nextafter directions; cloud points",
                              "comparisons":normal, "by_n":[
                                  {"n":n,"max_abs_err_m":max(r["max_abs_err_m"] for r in normal if r["n"]==n),
                                   "tie_rows":sum(r["tie_rows"] for r in normal if r["n"]==n),
                                   "query_rows":sum(r["n"] for r in normal if r["n"]==n)}
                                  for n in (1,37,512,5120,16384)]}
result["pathological_sixth_neighbour_ties"]=adversarial
s=SceneMap([-.3,-.75,-.05],[1.1,.75,.75]); rng=np.random.default_rng(12)
s.state.fill(0); s.state[25:70,20:90,5:32]=1; s.state[76:99,50:110,5:65]=-1
ijk=np.argwhere(s.state==1); s.cloud=s.lo+(ijk+rng.random(ijk.shape))*s.res
mask=s.obstacles(); m=torch.tensor(mask,device=D)
first_ms,g=timed(lambda:edt_tensor(m,s.res))
cpu_ms,ref=timed(lambda:s.esdf_from(mask))
result["metric_edt"]={"shape":list(s.shape),"res_m":s.res,"occupied_voxels":int(mask.sum()),
                      "max_abs_err_m":float(np.max(np.abs(g.cpu().numpy()-ref))),
                      "first_after_warmup_ms":first_ms,"gpu_median_ms":median_ms(lambda:edt_tensor(m,s.res)),
                      "scipy_median_ms":median_ms(lambda:s.esdf_from(mask),5),
                      "gpu_timer":"resident mask and output, synchronize after each transform"}
gates = []
for d in [0.,.002,.5,1.]:
    target=rng.random((37,45,23))<d
    t=edt_tensor(torch.tensor(target,device=D),.013,empty=not target.any()).cpu().numpy()
    r=(ndimage.distance_transform_edt(~target)*.013).astype(np.float32)
    gates.append({"density":d, "max_abs_err_m":float(np.abs(t-r).max())})
result["edt_edge_cases"]={"shape":[37,45,23],"res_m":.013,"cases":gates}
cpu=NearField(lambda:s,{})
gpu=NearField(lambda:s,{})
gpu.gpu=GPUNearField(D)
out=[]
for n in (1,37,512,5120,16384):
    x=rng.uniform(s.lo,s.hi,(n,3))
    gms,gd=timed(lambda:gpu.distance(x))
    cms,cd=timed(lambda:cpu.distance(x))
    out.append({"n":n, "first_gpu_ms":gms,"first_cpu_ms":cms,
                "warm_gpu_median_ms":median_ms(lambda:gpu.distance(x)),
                "warm_cpu_median_ms":median_ms(lambda:cpu.distance(x)),
                "max_abs_err_m":float(abs(gd-cd).max())})
xs=[rng.uniform(s.lo,s.hi,(512,3)) for _ in range(4)]
expected=[cpu.distance(x, unknown=bool(i%2)) for i,x in enumerate(xs)]
with ThreadPoolExecutor(2) as pool:
    got=list(pool.map(lambda ix:gpu.distance(ix[1],unknown=bool(ix[0]%2)), enumerate(xs)))
result["threaded_equivalence"]={"queries":4,"workers":2,"max_abs_err_m":max(float(abs(a-b).max()) for a,b in zip(expected,got))}
result["near_timings"]={"shape":list(s.shape), "res_m":s.res, "cloud_points":len(s.cloud),
                        "struct_cache":"Empty for first N=1 call on each backend, then populated. Medians of seven complete CPU-returned queries.",
                        "results":out,"query_rows":gpu.gpu.query_rows,"cpu_tie_rows":int(gpu.gpu.tie_rows)}
outpath=Path(__file__).with_name("geometry.json")
outpath.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({k:v for k,v in result.items() if k not in ("filter_equivalence",)},indent=2))
print(result["filter_equivalence"]["by_n"])
