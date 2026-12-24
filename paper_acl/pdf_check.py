"""Offline PDF extraction/rendering via the system Ghostscript library."""
import ctypes as ct
from pathlib import Path

def gs(*args):
    lib=ct.CDLL('libgs.so.9')
    instance=ct.c_void_p()
    assert lib.gsapi_new_instance(ct.byref(instance),None)==0
    options=['gs','-dSAFER','-dBATCH','-dNOPAUSE','-q',*args,'main.pdf']
    argv=(ct.c_char_p*len(options))(*(s.encode() for s in options))
    status=lib.gsapi_init_with_args(instance,len(argv),argv)
    lib.gsapi_exit(instance)
    lib.gsapi_delete_instance(instance)
    if status not in (0,-101): raise RuntimeError(status)

def pages():
    for p in Path('.cache').glob('page*.txt'):p.unlink()
    gs('-sDEVICE=txtwrite','-sOutputFile=.cache/page%02d.txt')
    return [p.read_text() for p in sorted(Path('.cache').glob('page*.txt'))]

if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        gs('-sDEVICE=png16m','-dTextAlphaBits=4','-dGraphicsAlphaBits=4','-r'+sys.argv[1],
           '-sOutputFile=.cache/view%02d.png')
    else:
        for i,p in enumerate(pages(),1):
            print(i,len(p.split()),' '.join(p.split())[:65], ' '.join(p.split())[-55:])
