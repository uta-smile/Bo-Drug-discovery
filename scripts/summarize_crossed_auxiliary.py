"""Independently reconstruct crossed-control outcomes before emitting paper results."""
from __future__ import annotations
import argparse,hashlib,json,math,os,sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,t,wilcoxon
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dense_block_campaign import FAMILIES
from molbo.metrics import degrade_to_rho
from dense_block_h1 import build_block,drop_censored
ROOT=Path(__file__).resolve().parents[1]
# Same override as scripts/crossed_auxiliary.py, so a staged recomputation can
# be summarized where it was written and only then swapped into place.
BASE=Path(os.environ.get("CROSSED_OUT") or (ROOT/"results"/"crossed_auxiliary_v1"))
# Alphabetical, because this dict fixes the row order of table_crossed.tex and
# that table is read beside table_families.tex and Fig. 3(b), which both run
# alphabetically; three sequences for one set of families is a reader's trap.
# Order is presentation only: every consumer pairs a family with its own budgets
# through the key, never through position. Do NOT mirror this reordering into
# BUDGETS in scripts/crossed_auxiliary.py -- that file is hashed into the
# artefacts' code_hash, so permuting it there would invalidate all 952 stored
# checkpoints and force a full recomputation for a cosmetic change.
BUDGETS={"cathepsin":(37,55),"cyp":(74,111),"dpp":(66,99),"hdac":(83,125),"jak":(200,300),"mmp":(55,82),"pi3k":(130,195)}
# QQ sits outside the 2x2: it is the uninformative reference, not a cell
# of the crossing. table_crossed.tex is built from CROSSED_ARMS, so the
# published 2x2 table keeps its four columns.
CROSSED_ARMS=("MM","MP","PM","PP")
UNINFORMATIVE_ARM="QQ"
# Superset; main() keeps only the contrasts the artefacts on disk can support.

CONTRAST_DEFS={"primary":("MM","PP"),"measured_gain":("MM","stl"),"permuted_gain":("PP","stl"),
 "response_measured_fit":("MM","MP"),"response_permuted_fit":("PM","PP"),
 "fit_measured_response":("MM","PM"),"fit_permuted_response":("MP","PP"),
 # The two rungs the gain decomposition needs, so that scripts/
 # decompose_gain.py can assert its ladder against what this file
 # publishes rather than against a second computation of its own.
 "uninformative_gain":("QQ","stl"),"distribution_gain":("PP","QQ")}
# The two contrasts the protocol planned as confirmatory, and the pair the
# manuscript Holm-adjusts over. Both need a p-value emitted, not just the first:
# a Holm adjustment quoted over a pair where only one member carries a computed
# p is an adjustment over a number typed by hand.
CONFIRMATORY=("primary","interaction")
# The six families of the original submission, as a fixed historical set. The
# manuscript cites the adjustment they gave as the contrast that makes the
# SEVENTH family -- not a larger effect -- the reason the claim changed, so
# this must not follow whatever families are on disk. Deriving it from BUDGETS
# would quietly restate the current result and destroy the comparison.
LEGACY_FAMILIES=("jak","cyp","dpp","hdac","mmp","pi3k")

def camel(name):
 """``response_measured_fit`` -> ``ResponseMeasuredFit``, the macro suffix."""
 return "".join(w.capitalize() for w in name.split("_"))

def holm(pvalues):
 """Holm adjusted p values, preserving labels and monotonicity.

 Implemented here rather than imported from family_inference_audit, which
 audits these macros: the audit re-derives the same adjustment from the same
 artefacts, and sharing one implementation would make that agreement
 automatic instead of evidence. Four lines are a cheap second opinion."""
 out={};running=0.
 for i,key in enumerate(sorted(pvalues,key=pvalues.get)):
  running=max(running,min(1.,(len(pvalues)-i)*pvalues[key]));out[key]=running
 return out
METRICS=("next_batch_top10","mean_selected_activity","predictive_rank_correlation",
 "acquisition_rank_vs_stl","batch_overlap_vs_stl","mean_sd","history_selection_ratio")

def recall_bounds(y, selected, k=10):
 """Bounds when an unstable argsort can choose among equal boundary values.

 Every value strictly above the kth largest is a hit; enough of the tied
 boundary values fill the remaining slots. A stored recall outside these
 bounds cannot be explained by sorting ties and indicates corrupt results.
 """
 y=np.asarray(y)
 cutoff=np.partition(y,len(y)-k)[len(y)-k]
 certain=set(np.flatnonzero(y>cutoff).tolist())
 tied=set(np.flatnonzero(y==cutoff).tolist())
 chosen=set(selected)
 slots=k-len(certain)
 fixed=len(chosen & certain)
 tied_chosen=len(chosen & tied)
 lower=fixed+max(0,slots-(len(tied)-tied_chosen))
 upper=fixed+min(slots,tied_chosen)
 return lower,upper

def checked_recall(y, selected, stored, *, context, k=10):
 """Validate recorded recall without assuming a platform's tie ordering."""
 hits=round(float(stored)*k)
 lo,hi=recall_bounds(y,selected,k)
 if not np.isfinite(stored) or abs(float(stored)-hits/k)>1e-10 or not lo<=hits<=hi:
  raise ValueError(f"{context}: saved recall {stored} is outside tie-aware "
                   f"bounds [{lo/k}, {hi/k}]")
 return hits/k,lo!=hi

class TieAudit:
 """Require one possible top-k set across policies, budgets and repeats."""
 def __init__(self,y,k=10):
  cutoff=np.sort(y)[-k]
  self.fixed=set(np.flatnonzero(y>cutoff))
  self.tied=set(np.flatnonzero(y==cutoff))
  self.slots=k-len(self.fixed)
  self.n=len(y)
  self.constraints={frozenset(self.tied): self.slots}

 def add(self,selected,hits):
  chosen=set(selected)
  if len(chosen)!=len(selected) or any(i<0 or i>=self.n for i in chosen):
   raise ValueError("invalid or duplicate selected compound")
  subset=frozenset(chosen & self.tied)
  required=hits-len(chosen & self.fixed)
  if self.constraints.setdefault(subset,required)!=required:
   raise ValueError("inconsistent hit counts for the same tied compounds")

 def validate(self,context):
  from scipy.optimize import milp, LinearConstraint, Bounds
  matrix=np.array([[i in group for i in sorted(self.tied)]
                   for group in self.constraints],dtype=float)
  rhs=np.array(list(self.constraints.values()))
  fit=milp(np.zeros(len(self.tied)),integrality=1,bounds=Bounds(0,1),
           constraints=LinearConstraint(matrix,rhs,rhs))
  if not fit.success or not np.array_equal(matrix@np.rint(fit.x),rhs):
   raise ValueError(f"{context}: no consistent top-k assignment across campaigns")


def fmean(values):
 """Exactly-rounded mean. ``math.fsum`` is order-independent; ``np.mean`` is not.

 Cross-family aggregates are built from a list in family order, so permuting the
 families' presentation order perturbed them in the last bit and stopped
 summary.json being byte-reproducible. fsum adds exactly and rounds once, so the
 answer is the same whatever order the families arrive in. Use it for every
 aggregate taken ACROSS families; within-family means over a sorted file glob
 are already in a fixed order and are left alone.
 """
 v=[float(x) for x in values]
 return math.fsum(v)/len(v)


def fstd(values,ddof=1):
 """Sample standard deviation on the same exactly-rounded footing as fmean."""
 v=[float(x) for x in values];m=fmean(v)
 return math.sqrt(math.fsum((x-m)**2 for x in v)/(len(v)-ddof))


def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def estimate(values,confirmatory=False):
 v=np.array(values,dtype=float);mean=fmean(v);sem=fstd(v)/math.sqrt(len(v));half=float(t.ppf(.975,len(v)-1)*sem)
 out={"mean":mean,"sem":sem,"ci95":[mean-half,mean+half],
  "families":len(v),"positive":int((v>0).sum()),"values":v.tolist(),"confirmatory":confirmatory}
 if confirmatory:
  out["p_two_sided"]=float(wilcoxon(v,alternative="two-sided",method="auto").pvalue) if np.any(v) else 1.
  # The signed-rank floor is a property of the sample size, not a constant:
  # 2/2**n, which is .03125 at the six families this ran on first and .015625
  # at seven. Typing it fixed would keep reporting the six-family floor beside
  # a seven-family p, understating the resolution the test actually has.
  out["minimum_two_sided_p"]=min(1.,2.**(1-len(v)))
 return out

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--stage",choices=["smoke","full"],required=True)
 p.add_argument("--emit-tex",action="store_true");a=p.parse_args();repeats=2 if a.stage=="smoke" else 32
 if a.emit_tex and a.stage!="full":p.error("only full results can update the manuscript")
 families={};records=[];hashes=set();max_legacy_error=0.;max_moment_error=0.;tie_ambiguous=0
 max_uninformative=0.
 # Per family, because the spread of a rank correlation between two
 # independent vectors is set by the pool size: the smallest pool carries
 # the widest null and so produces the largest realised value. Reporting
 # only the global maximum would make a pool-size effect look like a leak.
 uninf_by_family={}
 # Which families were run is a property of the artefacts on disk. BUDGETS
 # stays the budget lookup and fixes the table's row order, but a family
 # present under results/crossed_auxiliary_v1/<stage>/ that BUDGETS does not
 # name would be dropped from every family-level estimate below while each one
 # still reported an n beside it -- a quietly six-family result on seven-family
 # data. Refuse instead, and say which family needs budgets.
 stage_dir=BASE/a.stage
 on_disk=sorted(d.name for d in stage_dir.iterdir() if d.is_dir()) if stage_dir.is_dir() else []
 unknown=[f for f in on_disk if f not in BUDGETS]
 if unknown:raise SystemExit(f"{stage_dir} holds campaign families BUDGETS does not "
                            f"name: {', '.join(unknown)}. Add their budgets to BUDGETS "
                            "so they enter the family-level estimates.")
 # Which arms the artefacts carry is read off disk, never assumed. The
 # uninformative arm postdates the first 952 checkpoints, and a summariser
 # that took it for granted would fail on every artefact written before it
 # -- including, during a recompute, the published set that
 # scripts/regenerate_report.py points this script at. Detection also keeps
 # the one-hash assertion below doing its own job rather than standing in
 # for an arm check it was never written to make.
 probe=next((f for d in on_disk for f in sorted((stage_dir/d).glob("*.json"))),None)
 if probe is None:raise SystemExit(f"{stage_dir} holds no campaign checkpoints")
 has_q=UNINFORMATIVE_ARM in json.loads(probe.read_text())["sequential"]
 ARMS=("stl",)+CROSSED_ARMS+((UNINFORMATIVE_ARM,) if has_q else ())
 CONTRASTS={k:v for k,v in CONTRAST_DEFS.items() if has_q or UNINFORMATIVE_ARM not in v}
 for family,budgets in BUDGETS.items():
  block,_=build_block(FAMILIES[family]);targets=list(FAMILIES[family].values())
  block,_=drop_censored(block,targets,pile_frac=.02,verbose=False);vals=block[targets].to_numpy(float)
  files=sorted((BASE/a.stage/family).glob("*.json"));assert len(files)==4*repeats,(family,len(files))
  outcomes={str(b):{arm:[] for arm in ARMS} for b in budgets};histories=set()
  replays={anchor:{arm:{m:[] for m in METRICS} for arm in ARMS} for anchor in ("stl","MM")}
  seen=set();legacy={str(b):json.loads((ROOT/"results"/f"winleak_{family}_b{b}.json").read_text()) for b in budgets}
  audits=[TieAudit(col) for col in vals.T]
  for file in files:
   c=json.loads(file.read_text());ti=c["target_index"];r=c["repeat"]
   assert (ti,r) not in seen and 0<=ti<4 and 0<=r<repeats;seen.add((ti,r))
   assert c["target"]==targets[ti] and c["budgets"]==list(budgets)
   assert c["signature"]["pool_hash"]==sha(vals)
   assert c["permutation_scope"]=="history" and c["audit"]["clean"];hashes.add(c["signature"]["code_hash"])
   assert (UNINFORMATIVE_ARM in c["sequential"])==has_q,(file,"mixed arm sets")
   # Historical observations per auxiliary target is a property of the family,
   # not a constant: cathepsin's 167-compound pool runs at 20 where the other six
   # run at 50. Take it from the artefact and reproduce the draw at that size, so
   # this checks the history that was actually used rather than a number typed
   # here as well as in the driver -- which is what would have to agree by luck.
   h=c["history_per_target"];histories.add(h)
   assert isinstance(h,int) and not isinstance(h,bool) and h>0 and 3*h<len(vals)
   hist=np.concatenate(c["history"]).astype(np.intp)
   assert len(c["history"])==3 and all(len(a)==h for a in c["history"])
   assert sha(hist)==c["history_hash"] and len(hist)==3*h and len(set(hist.tolist()))==3*h
   initial=np.array(c["initial"],dtype=np.intp);assert len(initial)==10 and sha(initial)==c["initial_hash"]
   seed=c["seed"]+1009*r+97*ti
   np.testing.assert_array_equal(hist,np.random.default_rng(seed).choice(np.arange(len(vals)),3*h,replace=False))
   np.testing.assert_array_equal(initial,np.random.default_rng(seed).choice(len(vals),10,replace=False))
   measured=[];permuted=[]
   for ai,rec in enumerate(c["permutations"]):
    loc=np.array(rec["locations"],dtype=np.intp);src=np.array(rec["source_indices"],dtype=np.intp);j=rec["target_column"]
    assert np.array_equal(loc,np.asarray(c["history"][ai]))
    assert j==[j for j in range(4) if j!=ti][ai]
    assert j!=ti and len(loc)==h and np.array_equal(np.sort(loc),np.sort(src))
    m=vals[loc,j];q=vals[src,j];assert np.array_equal(np.sort(m),np.sort(q))
    max_moment_error=max(max_moment_error,abs(float(m.mean()-q.mean())),abs(float(m.var()-q.var())))
    measured.append(m);permuted.append(q)
   assert sha(np.concatenate(measured))==c["measured_response_hash"]
   assert sha(np.concatenate(permuted))==c["permuted_response_hash"]
   # The uninformative responses, redrawn here from the seed the
   # checkpoint recorded. Reproducing the draw is what makes this rung
   # verified rather than merely stored: a noise arm nobody can redraw
   # is a number the artefact asserts about itself.
   if has_q:
    gq=np.random.default_rng(c["uninformative_seed"])
    randomized=[]
    assert len(c["uninformative"])==3
    for ai,rec in enumerate(c["uninformative"]):
     loc=np.array(rec["locations"],dtype=np.intp);j=rec["target_column"]
     assert np.array_equal(loc,np.asarray(c["history"][ai]))
     assert j==[j for j in range(4) if j!=ti][ai]
     assert rec["requested_rho"]==c["uninformative_rho"]
     full=degrade_to_rho(vals[:,j],c["uninformative_rho"],gq)
     got=float(spearmanr(full,vals[:,j]).statistic)
     assert abs(got-rec["achieved_correlation"])<1e-12,(file,"noise redraw")
     max_uninformative=max(max_uninformative,abs(got))
     u=uninf_by_family.setdefault(family,{"n_pool":int(len(vals)),"max_abs_rho":0.,"draws":0})
     u["max_abs_rho"]=max(u["max_abs_rho"],abs(got));u["draws"]+=1
     randomized.append(full[loc])
    assert sha(np.concatenate(randomized))==c["uninformative_response_hash"]
   y=vals[:,ti]
   for arm in ARMS:
    run=c["sequential"][arm];idx=run["selected"]
    assert len(idx)==max(budgets) and len(set(idx))==max(budgets) and idx[:10]==initial.tolist()
    for step in run["steps"]:
     state=c["parameter_states"][step["parameter_state"]]
     observed=np.array(idx[:step["n_observed"]],dtype=np.intp)
     np.testing.assert_array_equal(observed,state["observed"])
     assert sha(observed)==step["parameter_state"]
     for donor in state["donors"].values():
      np.testing.assert_allclose(donor["task_means"][0],y[observed].mean(),rtol=1e-12,atol=1e-12)
      scale=float(y[observed].std());scale=scale if scale>1e-12 else 1.
      np.testing.assert_allclose(donor["task_scales"][0],scale,rtol=1e-12,atol=1e-12)
    for b in budgets:
     value,ambiguous=checked_recall(y,idx[:b],run["recall"][str(b)],
      context=f"{file}: {arm} budget {b}")
     tie_ambiguous+=int(ambiguous)
     audits[ti].add(idx[:b],round(10*value))
     outcomes[str(b)][arm].append(value)
     if arm in ("stl","MM"):
      old=legacy[str(b)]["arms"]["stl" if arm=="stl" else "mt"]["recall"][ti*32+r]
      max_legacy_error=max(max_legacy_error,abs(value-old))
   for anchor in ("stl","MM"):
    for arm in ARMS:
     for metric in METRICS:
      budget_means=[]
      for b in budgets:
       rows=[v["by_budget"][str(b)][arm] for v in c["replay"] if v["anchor"]==anchor and str(b) in v["by_budget"]]
       for row in rows:
        hits=row["next_batch_top10"]
        if metric!=METRICS[0]:continue
        audits[ti].add(row["selected"],hits)
        lo,hi=recall_bounds(y,row["selected"])
        if not isinstance(hits,int) or not lo<=hits<=hi:
         raise ValueError(f"{file}: replay {anchor}/{arm} budget {b}: "
                          f"saved hits {hits} outside tie-aware bounds [{lo}, {hi}]")
       values=[row[metric] for row in rows if row[metric] is not None]
       if values:budget_means.append(float(np.mean(values)))
      if budget_means:replays[anchor][arm][metric].append(float(np.mean(budget_means)))
   records.append({"family":family,"target":targets[ti],"repeat":r,"path":str(file.relative_to(ROOT)),
    "sha256":hashlib.sha256(file.read_bytes()).hexdigest()})
  assert len(histories)==1,(family,"mixed history per target",sorted(histories))
  for target,audit in zip(targets,audits):audit.validate(f"{family}/{target}")
  gains={arm:float(np.mean([np.mean(np.array(outcomes[str(b)][arm])-np.array(outcomes[str(b)]["stl"]))*100 for b in budgets])) for arm in ARMS}
  contrasts={name:float(np.mean([np.mean(np.array(outcomes[str(b)][x])-np.array(outcomes[str(b)][z]))*100 for b in budgets])) for name,(x,z) in CONTRASTS.items()}
  contrasts["interaction"]=gains["MM"]-gains["MP"]-gains["PM"]+gains["PP"]
  replay={anchor:{arm:{m:float(np.mean(v)) if v else None for m,v in data.items()} for arm,data in arms.items()} for anchor,arms in replays.items()}
  families[family]={"gains":gains,"contrasts":contrasts,"replay":replay,
   "budget_means":{b:{arm:float(np.mean(v)) for arm,v in arms.items()} for b,arms in outcomes.items()}}
 assert len(hashes)==1 and max_legacy_error==0.,("baseline mismatch",max_legacy_error)
 summaries={name:estimate([f["contrasts"][name] for f in families.values()],name in CONFIRMATORY and a.stage=="full") for name in list(CONTRASTS)+["interaction"]}
 # The family-wise claim rests on the Holm adjustment over the confirmatory
 # pair, which was typed by hand into both documents with nothing producing it.
 # It is computed here, beside the raw p values it adjusts.
 raw={n:summaries[n]["p_two_sided"] for n in CONFIRMATORY
  if summaries[n].get("p_two_sided") is not None}
 adjusted=holm(raw) if len(raw)==len(CONFIRMATORY) else {}
 legacy=legacy_adjusted={}
 if adjusted and set(LEGACY_FAMILIES)<=set(families):
  legacy={n:estimate([families[f]["contrasts"][n] for f in LEGACY_FAMILIES],True)
   for n in CONFIRMATORY}
  legacy_adjusted=holm({n:r["p_two_sided"] for n,r in legacy.items()})
 confirmatory={"families":len(families),"raw":raw,"holm":adjusted,
  "legacy_families":list(LEGACY_FAMILIES),
  "legacy_raw":{n:r["p_two_sided"] for n,r in legacy.items()},
  "legacy_holm":legacy_adjusted,
  "legacy_positive":{n:r["positive"] for n,r in legacy.items()}}
 replay_summary={anchor:{arm:{m:fmean([f["replay"][anchor][arm][m] for f in families.values() if f["replay"][anchor][arm][m] is not None]) for m in METRICS} for arm in ARMS} for anchor in ("stl","MM")}
 # How far the most extreme realised correlation sits from zero, measured
 # in that family's own sampling standard deviation 1/sqrt(n-1). Under
 # independence this is the maximum of a few hundred roughly standard
 # normal draws, so values near three are expected and a value far above
 # three would be the thing worth explaining.
 for _f,_u in uninf_by_family.items():
  _u["sampling_sd"]=1/math.sqrt(_u["n_pool"]-1)
  _u["max_sampling_sds"]=_u["max_abs_rho"]/_u["sampling_sd"]
 max_sd_ratio=max((u["max_sampling_sds"] for u in uninf_by_family.values()),default=None)
 report={"stage":a.stage,"families":families,"estimates":summaries,"replay":replay_summary,
  "confirmatory":confirmatory,
  "audit":{"clean":True,"cases":len(records),"budget_campaigns_per_arm":len(records)*2,
   "max_legacy_recall_difference":max_legacy_error,"max_moment_error":max_moment_error,
   "max_uninformative_correlation":(max_uninformative if has_q else None),
   "uninformative_by_family":(uninf_by_family if has_q else None),
   "uninformative_max_sampling_sds":(max_sd_ratio if has_q else None),
   "code_hash":list(hashes)[0],"statistical_unit":"protein family",
   "tie_ambiguous_recall_checks":tie_ambiguous},"manifest":records}
 (BASE/a.stage/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
 if a.emit_tex:
  out=ROOT/"report"/"generated"
  def macro(name,value):return "\\newcommand{\\cross"+name+"}{"+value+"}\n"
  tex="% Generated by scripts/summarize_crossed_auxiliary.py; do not edit.\n"
  for name,rec in summaries.items():
   suffix="".join(w.capitalize() for w in name.split("_"));tex+=macro(suffix,f"{rec['mean']:+.2f}")
   tex+=macro(suffix+"Ci",f"[{rec['ci95'][0]:+.2f},{rec['ci95'][1]:+.2f}]")
   tex+=macro(suffix+"Positive",str(rec["positive"]))
   # %g, not %.5f: the exact signed-rank p is 2/2**n, which needs six decimals
   # at seven families (0.015625) and would print as a rounded 0.01562.
   if rec["confirmatory"]:tex+=macro(suffix+"P",f"{rec['p_two_sided']:.6g}")
  # The confirmatory probabilities, raw and adjusted, at the precision the
  # value actually has: 2/2**n and its Holm multiple are exact dyadic
  # rationals, so rounding them would invent a precision limit that is not
  # there and force every reader and checker to agree on a tie-break. One
  # macro per quantity, used in both documents, decides this once.
  if adjusted:
   for name in CONFIRMATORY:
    tex+=macro(camel(name)+"PHolm",f"{adjusted[name]:.6g}")
   tex+=macro("PFloor",f"{summaries[CONFIRMATORY[0]]['minimum_two_sided_p']:.6g}")
  if legacy_adjusted:
   tex+=macro("LegacyFamilies",str(len(LEGACY_FAMILIES)))
   tex+=macro("LegacyPFloor",
    f"{legacy[CONFIRMATORY[0]]['minimum_two_sided_p']:.6g}")
   for name in CONFIRMATORY:
    tex+=macro("Legacy"+camel(name)+"P",f"{legacy[name]['p_two_sided']:.6g}")
    tex+=macro("Legacy"+camel(name)+"PHolm",f"{legacy_adjusted[name]:.6g}")
    tex+=macro("Legacy"+camel(name)+"Positive",str(legacy[name]["positive"]))
  tex+=macro("Campaigns",str(repeats*4))
  # How many families the estimates were actually taken over. The manuscript
  # writes three /6 denominators beside these macros; at seven families on disk
  # a typed 6 would under-report the count the test was run at.
  tex+=macro("Families",str(len(families)))
  for anchor in ("stl","MM"):
   for arm in ARMS:
    prefix=("StlAnchor" if anchor=="stl" else "MtAnchor")+arm.upper()
    tex+=macro(prefix+"BatchHits",f"{replay_summary[anchor][arm]['next_batch_top10']:.3f}")
  if has_q:
   # The uninformative arm's realised correlations, emitted so the prose
   # and the artefact cannot drift apart.
   _small=min(uninf_by_family.items(),key=lambda kv:kv[1]["n_pool"])
   tex+=macro("UninfDraws",str(sum(u["draws"] for u in uninf_by_family.values())))
   tex+=macro("UninfCorrMax",f"{max(u['max_abs_rho'] for u in uninf_by_family.values()):.2f}")
   tex+=macro("UninfPool",str(_small[1]["n_pool"]))
   tex+=macro("UninfPoolFamily",_small[0])
   tex+=macro("UninfCorrSd",f"{_small[1]['sampling_sd']:.3f}")
   tex+=macro("UninfCorrMaxSd",f"{max_sd_ratio:.1f}")
  (out/"macros_crossed.tex").write_text(tex,encoding="utf8")
  rows=[r"\begin{tabular}{lrrrr}",r"\toprule",r"Family & $\mathrm{MM}$ $-$ \stl{} & $\mathrm{MP}$ $-$ \stl{} & $\mathrm{PM}$ $-$ \stl{} & $\mathrm{PP}$ $-$ \stl{} \\",r"\midrule"]
  for family in BUDGETS:
   label="PI3K" if family=="pi3k" else family.upper()
   values=["$"+f"{families[family]['gains'][arm]:+.2f}"+"$" for arm in CROSSED_ARMS]
   rows.append(label+" & "+" & ".join(values)+r" \\")
  means=["$"+f"{fmean([f['gains'][arm] for f in families.values()]):+.2f}"+"$" for arm in CROSSED_ARMS]
  rows += [r"\midrule","Mean & "+" & ".join(means)+r" \\",r"\bottomrule",r"\end{tabular}"]
  (out/"table_crossed.tex").write_text("\n".join(rows)+"\n",encoding="utf8")
 print(json.dumps({"audit":report["audit"],"estimates":summaries,"replay":replay_summary},indent=2))

if __name__=="__main__":main()
