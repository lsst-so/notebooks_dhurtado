'''
Single source of truth for the RINGSS data directory, portable across layouts.

DATADIR resolves (first match wins):
  1. $RINGSS_DATADIR, if set;
  2. <repo>/datadir  -- two levels up from this file, i.e. the sotn-009 layout
     (python/diego/ringss_paths.py -> <repo>/datadir), when that folder exists;
  3. the folder containing this file -- the flat "ringsim" layout, where
     zmat.json / weights.json / testsimul_results.csv sit alongside the scripts.

All candidates are absolute, so the persistent files are found regardless of the
current working directory or where the pipeline is imported/called from.
'''
import os

_here = os.path.dirname(os.path.abspath(__file__))
_repo_datadir = os.path.join(os.path.dirname(os.path.dirname(_here)), 'datadir')

DATADIR = os.environ.get('RINGSS_DATADIR') or (
    _repo_datadir if os.path.isdir(_repo_datadir) else _here
)


def datapath(name):
    '''Absolute path to a file inside the data directory.'''
    return os.path.join(DATADIR, name)
