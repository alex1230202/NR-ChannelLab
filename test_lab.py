import unittest
import itertools
import csv
import gzip
from collections import defaultdict
from sweep import nr, np, OUT


class Checks(unittest.TestCase):
    def test_gold_recurrence(self):
        # Separate array recurrence, not the register implementation.
        for slot,l,nid in [(0,2,42),(9,11,65535),(4,5,123)]:
            init = (131072*(slot*14+l+1)*(2*nid+1)+2*nid) % 2**31
            a, b = [1]+[0]*30, list(map(int, f'{init:031b}'[::-1]))
            for i in range(1700):
                a.append(a[i]^a[i+3])
                b.append(sum(b[i:i+4])%2)
            s = np.array([1-2*(u^v) for u,v in zip(a[1600:1672],b[1600:1672])])
            np.testing.assert_allclose(nr.dmrs(l,slot,nid),(s[::2]+1j*s[1::2])/np.sqrt(2))

    def test_resource_grid(self):
        self.assertEqual(sum(nr.N+nr.CP),1920)
        for c in (1,2,4):
            p,d = nr.masks(c)
            self.assertFalse((p&d).any())
            self.assertEqual(p.sum(),36*c)
            self.assertEqual(d.sum(),72*(14-c))
            self.assertEqual(np.where(p[:,0])[0].tolist(),{1:[2],2:[2,11],4:[2,5,8,11]}[c])

    def test_modulation(self):
        b = np.array(list(itertools.product([0,1],repeat=4)))
        np.testing.assert_equal(nr.demap(nr.qam(b)), b)
        self.assertAlmostEqual(np.mean(abs(nr.qam(b))**2),1)

    def test_waveform(self):
        b,t,_ = nr.inputs(532,200)
        x = nr.grid(b[None],2)
        y = nr.waveform(x,t[None])
        np.testing.assert_allclose(y,x*(t@nr.BASIS),atol=1e-12)

    def test_noiseless_flat(self):
        ls = np.full((2,144),.24-.367j)
        np.testing.assert_allclose(nr.interpolate(ls,4),.24-.367j)

    def test_posterior(self):
        p,d = nr.masks(2)
        w,post = nr.wiener(2,120,.01)
        rf = (nr.BASIS.T*nr.POWER)@nr.BASIS.conj()
        full = np.kron(nr.time_cov(120),rf)
        gram = full[p.ravel()][:,p.ravel()]+.01*np.eye(p.sum())
        np.testing.assert_allclose(w@gram,full[:,p.ravel()],atol=1e-11)
        self.assertTrue(np.all((post>=0)&(post<=1)))

    def test_round_and_clip(self):
        np.testing.assert_equal(nr.quant(np.array([-9,.5/32,1.5/32,6]),8,5),[-128,0,2,127])
        x = np.array([[1+.5j, -1j]])
        w = np.array([[.5-.25j, .25+.5j]])
        np.testing.assert_equal(nr.fixed(x,w,8),x@w.T)

    def test_pilot_only(self):
        with np.load(OUT/'example.npz') as z:
            p = z['pilot']
            h,choice = nr.select_prior((z['rx'][p]/z['tx'][p])[None],4,.01)
            np.testing.assert_allclose(h[0],z['bank'],atol=1e-10)
            self.assertNotIn(350,choice)

    def test_monte_carlo(self):
        with (OUT/'summary.csv').open() as f:
            ratios = [float(r['mse'])/float(r['predicted_mse']) for r in csv.DictReader(f)
                      if r['method']=='LMMSE']
        self.assertEqual(len(ratios),36)
        self.assertLess(max(abs(np.array(ratios)-1)),.2)

    def test_recount(self):
        def key(r):
            return tuple(r[k] for k in ('kmh','pilots','snr','method'))
        groups = defaultdict(list)
        with gzip.open(OUT/'trials.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                groups[key(r)].append(r)
        self.assertEqual(len(groups),288)
        with (OUT/'summary.csv').open() as f:
            for r in csv.DictReader(f):
                g = groups.pop(key(r))
                self.assertEqual(len({t['seed'] for t in g}),96)
                def total(k):
                    return sum(float(t[k]) for t in g)
                self.assertAlmostEqual(float(r['ber']),total('errors')/total('bits'))
                self.assertAlmostEqual(float(r['common_ber']),total('common_errors')/(96*2880))
                self.assertAlmostEqual(float(r['nmse']),total('squared_error')/total('power'))
        self.assertFalse(groups)

    def test_shift_control(self):
        with (OUT/'holdout.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),1152)
        self.assertEqual({int(r['seed']) for r in rows},set(range(8001,8129)) | set(range(9001,9129)))
        self.assertTrue(all(0<=int(r['errors'])<=2880 for r in rows))
