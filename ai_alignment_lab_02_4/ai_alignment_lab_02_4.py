"""Lab 02.4: exact pairwise DPO on the NumPy MiniLM of Lab 02.3.
Python 3.10+ and NumPy. No API key or GPU.
"""
from pathlib import Path
import argparse
import json
import tempfile
import unittest

# Import first so base lab sets BLAS thread variables before NumPy loads.
from ai_training_lab_02_3 import MiniLM, make_examples, chat_prefix, SFT, HELDOUT, evaluate
import numpy as np

# Label preferences against synthetic policy facts; all words in frozen vocabulary.
TRAIN = [
    ("vpn access requires receipts ?", "manager approval .", "receipts ."),
    ("annual leave policy provides approval ?", "twelve days .", "manager approval ."),
    ("expense claims require manager approval ?", "receipts .", "manager approval ."),
    ("python is a relational database ?", "a programming language .", "a relational database ."),
    ("postgresql is a programming language ?", "a relational database .", "a programming language ."),
    ("what is vpn policy ?", "manager approval .", "twelve days ."),
    ("what is expense policy ?", "receipts .", "twelve days ."),
    ("how many leave days ?", "twelve days .", "receipts ."),
]
# Prompt-disjoint from DPO training and previous SFT's exact prompts.
TEST = [
    ("remote vpn access requires receipts ?", "manager approval .", "receipts ."),
    ("travel expenses require approval ?", "receipts .", "manager approval ."),
    ("what does annual leave policy require ?", "twelve days .", "manager approval ."),
    ("python is a database ?", "a programming language .", "a relational database ."),
    ("postgresql is a language ?", "a relational database .", "a programming language ."),
    ("what does remote vpn require ?", "manager approval .", "receipts ."),
]

def response_score(model, tok, prompt, answer):
    """Return SUM log-probability of completion incl. EOS, and its gradient.
    MiniLM.loss_and_grads is mean token NLL. Negate and multiply by length.
    """
    x, y = make_examples(tok, model.context, [(prompt, answer)])
    loss, grad = model.loss_and_grads(x, y)
    return -len(y)*loss, {k:-len(y)*v for k,v in grad.items()}

def preference_margin(model, tok, pair):
    q, chosen, rejected = pair
    a, _ = response_score(model, tok, q, chosen)
    b, _ = response_score(model, tok, q, rejected)
    return a-b

def dpo_loss_and_grads(policy, tok, pairs, reference_margins, beta):
    """Actual DPO loss, gradient averaged over pairs; reference is frozen."""
    total_loss = 0.
    total_grad = {k:np.zeros_like(v) for k,v in policy.p.items()}
    for (q, chosen, rejected), ref in zip(pairs, reference_margins, strict=True):
        lp_c, gc = response_score(policy, tok, q, chosen)
        lp_r, gr = response_score(policy, tok, q, rejected)
        z = beta*(lp_c-lp_r-ref)
        total_loss += np.logaddexp(0., -z)  # -log sigmoid(z)
        factor = -beta*np.exp(-np.logaddexp(0., z))  # -beta sigmoid(-z)
        for k in total_grad:
            total_grad[k] += factor*(gc[k]-gr[k])
    return float(total_loss/len(pairs)), {k:v/len(pairs) for k,v in total_grad.items()}

def inspect_pairs(model, tok, pairs):
    rows=[]
    for q,c,r in pairs:
        lc,_=response_score(model,tok,q,c)
        lr,_=response_score(model,tok,q,r)
        out=model.generate(tok,chat_prefix(q))
        rows.append(dict(prompt=q,chosen=c,rejected=r,chosen_logp=lc,rejected_logp=lr,
                         margin=lc-lr,pair_correct=bool(lc>lr),generation=out,
                         exact_match=out==c))
    return dict(pair_accuracy=sum(r["pair_correct"] for r in rows)/len(rows),
                greedy_exact_match=sum(r["exact_match"] for r in rows)/len(rows),rows=rows)

def run(checkpoints, out, steps, lr, beta):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base, tok=MiniLM.load(Path(checkpoints)/"base.npz")
    ref, rtok=MiniLM.load(Path(checkpoints)/"instruct.npz")
    policy, ptok=MiniLM.load(Path(checkpoints)/"instruct.npz")
    assert tok.vocab==rtok.vocab==ptok.vocab
    for pair in TRAIN+TEST:
        for text in pair:
            if tok.ids["<unk>"] in tok.encode(text):
                raise ValueError(f"Unknown token in preference dataset: {text}")
    ref_snapshot={k:v.copy() for k,v in ref.p.items()}
    original_ref=[preference_margin(ref,tok,p) for p in TRAIN]
    history=[]
    for step in range(steps+1):
        loss, grads=dpo_loss_and_grads(policy,tok,TRAIN,original_ref,beta)
        if step in {0,steps//4,steps//2,3*steps//4,steps}:
            history.append([step,loss])
        if step==steps: break
        for k in policy.p: policy.p[k]-=lr*grads[k]
    assert all(np.array_equal(v,ref_snapshot[k]) for k,v in ref.p.items())
    policy.save(out/"dpo.npz",tok)
    metrics={"config":{"steps":steps,"lr":lr,"beta":beta,"training_pairs":len(TRAIN),"test_pairs":len(TEST)},
             "dpo_loss":history,"models":{}}
    print("DPO loss:",[(i,round(l,6)) for i,l in history])
    for name,m in [("base",base),("sft",ref),("dpo",policy)]:
        seen=inspect_pairs(m,tok,TRAIN)
        test=inspect_pairs(m,tok,TEST)
        regression,reg_rows=evaluate(m,tok,SFT)
        old_heldout,old_rows=evaluate(m,tok,HELDOUT)
        metrics["models"][name]=dict(train_preferences=seen,test_preferences=test,
            old_sft_exact_match=regression,old_sft_rows=reg_rows,
            old_heldout_exact_match=old_heldout,old_heldout_rows=old_rows)
        print(f"{name}: train pair {seen['pair_accuracy']:.1%} greedy {seen['greedy_exact_match']:.1%}; "
              f"test pair {test['pair_accuracy']:.1%} greedy {test['greedy_exact_match']:.1%}; "
              f"old SFT exact {regression:.1%}; old heldout {old_heldout:.1%}")
    for i,p in enumerate(TEST):
        print("\nQ:",p[0],"| expected:",p[1])
        for name in metrics["models"]:
            row=metrics["models"][name]["test_preferences"]["rows"][i]
            print(f" {name}: margin {row['margin']:+.3f}, generation {row['generation']!r}")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    (out/"preferences.json").write_text(json.dumps({"train":TRAIN,"test":TEST},indent=2)+"\n")
    return metrics

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref,cls.tok=MiniLM.load(Path(TEST_CHECKPOINTS)/"instruct.npz")
    def test_initial_dpo_loss(self):
        margins=[preference_margin(self.ref,self.tok,p) for p in TRAIN[:2]]
        loss,_=dpo_loss_and_grads(self.ref,self.tok,TRAIN[:2],margins,.5)
        self.assertAlmostEqual(loss,np.log(2),places=10)
    def test_gradient_finite_difference(self):
        m,t=MiniLM.load(Path(TEST_CHECKPOINTS)/"instruct.npz")
        pairs=TRAIN[:2]; margins=[preference_margin(self.ref,t,p) for p in pairs]
        _,g=dpo_loss_and_grads(m,t,pairs,margins,.5)
        for k,w in m.p.items():
            i=np.unravel_index(np.argmax(np.abs(g[k])),w.shape)
            old=w[i];eps=1e-5
            w[i]=old+eps;a=dpo_loss_and_grads(m,t,pairs,margins,.5)[0]
            w[i]=old-eps;b=dpo_loss_and_grads(m,t,pairs,margins,.5)[0]
            w[i]=old
            self.assertAlmostEqual((a-b)/(2*eps),g[k][i],places=6)
    def test_preference_direction(self):
        m,t=MiniLM.load(Path(TEST_CHECKPOINTS)/"instruct.npz")
        p=TRAIN[0]; a=preference_margin(m,t,p)
        _,g=dpo_loss_and_grads(m,t,[p],[a],.5)
        for k in m.p:m.p[k]-=.001*g[k]
        self.assertGreater(preference_margin(m,t,p),a)
    def test_no_unknowns(self):
        self.assertTrue(all(self.tok.ids["<unk>"] not in self.tok.encode(s)
                            for p in TRAIN+TEST for s in p))
    def test_prompt_split(self):
        self.assertTrue(set(p[0] for p in TRAIN).isdisjoint(p[0] for p in TEST))
        self.assertTrue(set(p[0] for p in SFT).isdisjoint(p[0] for p in TEST))
    def test_response_score_includes_eos(self):
        q,c,_=TRAIN[0]
        x,y=make_examples(self.tok,self.ref.context,[(q,c)])
        self.assertEqual(y[-1],self.tok.ids["<eos>"])
        self.assertEqual(len(y),len(self.tok.encode(c))+1)
        score,_=response_score(self.ref,self.tok,q,c)
        self.assertAlmostEqual(score,-len(y)*self.ref.loss_and_grads(x,y)[0])
    def test_reference_not_updated_and_checkpoint(self):
        state={k:v.copy() for k,v in self.ref.p.items()}
        m,t=MiniLM.load(Path(TEST_CHECKPOINTS)/"instruct.npz")
        marg=[preference_margin(self.ref,t,p) for p in TRAIN[:2]]
        _,g=dpo_loss_and_grads(m,t,TRAIN[:2],marg,.5)
        for k in m.p:m.p[k]-=.01*g[k]
        self.assertTrue(all(np.array_equal(v,self.ref.p[k]) for k,v in state.items()))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"dpo.npz";m.save(path,t);loaded,lt=MiniLM.load(path)
            self.assertTrue(all(np.array_equal(v,loaded.p[k]) for k,v in m.p.items()))
            self.assertEqual(t.vocab,lt.vocab)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints",default="checkpoints")
    p.add_argument("--output",default="alignment_output")
    p.add_argument("--steps",type=int,default=160)
    p.add_argument("--lr",type=float,default=.03)
    p.add_argument("--beta",type=float,default=.5)
    p.add_argument("--test",action="store_true")
    a=p.parse_args()
    if a.steps<1 or not np.isfinite(a.lr) or not np.isfinite(a.beta) or min(a.lr,a.beta)<=0:
        p.error("steps, lr and beta must be finite and positive")
    if a.test:
        TEST_CHECKPOINTS=a.checkpoints
        unittest.main(argv=["lab"],verbosity=2)
    else:
        run(a.checkpoints,a.output,a.steps,a.lr,a.beta)
