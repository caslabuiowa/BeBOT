# Put on PYTHONPATH to run upstream example scripts headless: matplotlib uses Agg and
# plt.show() (plus interpreter exit) saves every open figure as PNG in the current
# directory instead of opening a window.
import atexit
import os

os.environ.setdefault('MPLBACKEND', 'Agg')
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    _count = [0]

    def _save_all(*args, **kwargs):
        for num in plt.get_fignums():
            fig = plt.figure(num)
            _count[0] += 1
            title = ''
            if fig.axes:
                title = fig.axes[0].get_title() or ''
            name = f'show_{_count[0]:02d}_{title}'.strip('_').replace(' ', '_').replace('/', '-')[:80]
            try:
                fig.savefig(name + '.png', dpi=80)
            except Exception as e:  # noqa: BLE001
                print(f'[headless] could not save figure {num}: {e}')
        plt.close('all')

    plt.show = _save_all
    atexit.register(_save_all)
except Exception as e:  # noqa: BLE001
    print(f'[headless] matplotlib patch failed: {e}')
