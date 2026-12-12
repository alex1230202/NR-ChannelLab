"""Paired slot experiments. Run from repository root."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import csv
import gzip
from pathlib import Path
import numpy as np
import nr

OUT = Path('results')
OUT.mkdir(exist_ok=True)
SEEDS = range(2001, 2097)


def write(name, rows):
    import io
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    raw = out.getvalue().encode()
    (OUT/name).write_bytes(gzip.compress(raw, mtime=0) if name.endswith('.gz') else raw)


def run():
    trials, summary, paired = [], [], []
    for speed in (3, 120, 350):
        bits, taps, noise = map(np.stack, zip(*(nr.inputs(s, speed) for s in SEEDS)))
        h = taps @ nr.BASIS
        for count in nr.POSITIONS:
            pilot, data = nr.masks(count)
            x = nr.grid(bits, count)
            clean = nr.waveform(x, taps)
            true = h[:, data]
            power = (abs(true)**2).sum(1)
            np.testing.assert_allclose(clean, x*h, atol=1e-12)
            for db in (0, 10, 20, 30):
                var = 10.**(-db/10)
                y = clean + noise * np.sqrt(var)
                ls = y[:, pilot] / x[:, pilot]
                w, post = nr.wiener(count, speed, var)
                wrong, _ = nr.wiener(count, 0, var)
                estimates = {'LS': nr.interpolate(ls, count)[:, data],
                             'static': ls @ wrong[data.ravel()].T,
                             'LMMSE': ls @ w[data.ravel()].T,
                             'CSI': true}
                estimates['bank'], choices = nr.select_prior(ls, count, var)
                for width in (8, 12, 16):
                    estimates[f'Q{width}'] = nr.fixed(ls, w[data.ravel()], width)
                common = nr.masks(4)[1][data]
                diffs = {}
                for name, hat in estimates.items():
                    err = (abs(hat-true)**2).sum(1)
                    z = y[:, data] / np.where(abs(hat)>1e-12, hat, 1e-12)
                    decisions = nr.demap(z) != bits[:, data, :]
                    errors = decisions.sum((1, 2))
                    common_errors = decisions[:, common].sum((1, 2))
                    diffs[name] = decisions.mean((1,2))
                    nbits = int(data.sum()*4)
                    meta = dict(kmh=speed, pilots=count, snr=db, method=name)
                    for i, seed in enumerate(SEEDS):
                        trials.append(dict(**meta, seed=seed, squared_error=err[i],
                                           power=power[i], errors=errors[i], bits=nbits, common_errors=common_errors[i],
                                           chosen_kmh=choices[i] if name=="bank" else ""))
                    summary.append(dict(**meta, slots=len(SEEDS), bits_per_slot=nbits,
                                        nmse=err.sum()/power.sum(), ber=errors.sum()/(nbits*len(SEEDS)),
                                        common_ber=common_errors.mean()/(4*common.sum()),
                                        predicted_mse=post[data].mean() if name=='LMMSE' else '',
                                        mse=err.mean()/data.sum()))
                rng = np.random.default_rng(74)
                resamples = rng.integers(0, len(SEEDS), size=(2000, len(SEEDS)))
                for a, b in [('bank','LS'), ('bank','LMMSE'), ('Q12','LMMSE'), ('static','LS')]:
                    d = diffs[a] - diffs[b]
                    lo, hi = np.percentile(d[resamples].mean(1), [2.5, 97.5])
                    paired.append(dict(kmh=speed,pilots=count,snr=db,method=a,baseline=b,
                                       delta_ber=d.mean(),low=lo,high=hi))
                if (speed,count,db)==(350,4,20):
                    np.savez(OUT/'example.npz', seed=SEEDS[0], bits=bits[0], taps=taps[0],
                             tx=x[0], rx=y[0], truth=h[0], pilot=pilot, data=data,
                             **{m: a[0] for m,a in estimates.items()})
    write('trials.csv.gz',trials)
    write('summary.csv',summary)
    write('paired.csv',paired)


if __name__ == '__main__':
    run()
