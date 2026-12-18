import unittest
from dataclasses import replace
from lifecycle import load_release, evaluate, Deployment, simulate_window, quality_gate

class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stable=load_release("stable")
        self.candidate=load_release("candidate")
        self.report=await evaluate(self.stable,self.candidate)

    async def test_gate(self):
        self.assertEqual(self.report["stable"]["accuracy"],.9)
        self.assertEqual(self.report["candidate"]["accuracy"],1)
        self.assertTrue(self.report["gate"]["passed"])

    async def test_bad_candidate(self):
        bad=load_release("bad")
        report=await evaluate(self.stable,bad)
        self.assertEqual(report["candidate"]["accuracy"],.8)
        with self.assertRaises(RuntimeError):
            Deployment(self.stable).start(bad,report)

    async def test_mutated_prompt_rejects_report(self):
        changed=replace(self.candidate,prompt=self.candidate.prompt+" changed")
        with self.assertRaises(RuntimeError):
            Deployment(self.stable).start(changed,self.report)

    async def test_sticky_canary_promotion_and_manual_rollback(self):
        d=Deployment(self.stable)
        d.start(self.candidate,self.report)
        routes=[d.route("u"+str(i)) for i in range(1000)]
        self.assertEqual(routes,[d.route("u"+str(i)) for i in range(1000)])
        self.assertTrue(50<routes.count(self.candidate)<150)
        self.assertEqual((await simulate_window(d))[0],"EXPAND_TO_50")
        self.assertTrue(all(d.route("u"+str(i))==self.candidate for i,r in enumerate(routes) if r==self.candidate))
        self.assertEqual((await simulate_window(d))[0],"PROMOTE")
        self.assertEqual(d.stable,self.candidate)
        d.rollback_release()
        self.assertEqual(d.stable,self.stable)

    async def test_rollback_on_failure(self):
        d=Deployment(self.stable)
        d.start(self.candidate,self.report)
        self.assertEqual((await simulate_window(d,degraded=True))[0],"ROLLBACK")
        self.assertEqual(d.stable,self.stable)
        self.assertIsNone(d.candidate)

    async def test_insufficient_samples(self):
        small=dict(self.report["candidate"],n=1)
        self.assertFalse(quality_gate(self.report["stable"],small,online=True)["passed"])

if __name__=="__main__":
    unittest.main()
