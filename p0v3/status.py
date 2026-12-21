from .common import ROOT
if __name__=='__main__':
    for suffix in ('fit.json','failure.json'):
        print(suffix,len(list(ROOT.rglob(suffix))))
