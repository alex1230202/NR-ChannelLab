"""Stress test on new seeds at 260 km/h. Only physical path delays change."""
from sweep import write, np, nr


def evaluate(seeds, speed, profiles):
    bits,taps,noise = map(np.stack, zip(*(nr.inputs(s,speed) for s in seeds)))
    pilot,data = nr.masks(4)
    x = nr.grid(bits,4)
    rows = []
    for label,delay in profiles:
        h = taps @ np.exp(-2j*np.pi*delay[:,None]*nr.F/nr.N)
        y = x*h + .1*noise
        ls = y[:,pilot]/x[:,pilot]
        bank,choices = nr.select_prior(ls,4,.01)
        broad,wide_choices = nr.select_prior(ls,4,.01,broad=True)
        for name,hat in [('LS',nr.interpolate(ls,4)[:,data]),('bank',bank),('broad',broad)]:
            err = (nr.demap(y[:,data]/hat) != bits[:,data,:]).sum((1,2))
            for i,s in enumerate(seeds):
                rows.append(dict(profile=label,method=name,seed=s,errors=err[i],bits=2880,
                                 kmh=speed, chosen_kmh={'bank':choices[i],'broad':wide_choices[i]}.get(name,'')))
            print(label,name,round(err.mean()/2880,6))
    return rows


def run():
    rows = evaluate(range(8001,8129),260,[('nominal', nr.DELAY),('shifted', np.array([0,2,4,8]))])
    rows += evaluate(range(9001,9129),295,[('fractional',np.array([0,1.7,4.3,6.6]))])
    write('holdout.csv',rows)


if __name__ == '__main__':
    run()
