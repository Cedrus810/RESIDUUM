"""Generate exact dyadic probes. Each tuple is (k, A, B) with optional UE8M0 scales."""
import math
import struct

# Order matches micro::Kind. Logical width, fraction bits, exponent bias, max power.
FORMATS = dict(f16=(16,10,15,15), half_acc=(16,10,15,15),
               bf16=(16,7,127,127), tf32=(32,10,127,127),
               e4m3=(8,3,7,8), e5m2=(8,2,15,15),
               int8=(8,0,0,6), int4=(4,0,0,2),
               mx8=(8,3,7,8), mx4=(4,1,1,2))


def encode(name, value):
    width, frac, bias, limit = FORMATS[name]
    if not bias:
        assert -(1<<(width-1)) <= value < (1<<(width-1)) and int(value)==value
        return int(value) % (1<<width)
    if not value:
        return 0
    exp = math.frexp(abs(value))[1]-1
    assert exp <= limit
    field = max(0, exp+bias)
    m = math.ldexp(abs(value), frac+bias-max(field,1))
    assert m.is_integer()
    bits = (field<<frac) + int(m) - ((1<<frac) if field else 0)
    return ((value<0)<<(width-1)) | (bits << (13 if width==32 else 0))


def output(name, value):
    if name.startswith('int'):
        return int(value)&0xffffffff
    fmt = '<e' if name=='half_acc' else '<f'
    try:
        data = struct.pack(fmt, value)
    except OverflowError:
        data = struct.pack(fmt, math.copysign(math.inf,value))
    return int.from_bytes(data,'little')


def operand(name, terms, scales):
    w = FORMATS[name][0]
    words = [0]*16
    total = 0
    for k,x,y in terms:
        for base,v in [(0,x),(8,y)]:
            index, offset = divmod(w*k,32)
            words[base+index] |= encode(name,v)<<offset
        total += math.ldexp(x*y, scales[k//32] if name=='mx4' else scales[0])
    sa = 127+scales[0]
    sb = 127
    if name=='mx4':
        sa |= (127+scales[1])<<8
        sb |= 127<<8
    return words+[sa,sb],total


def cases(name):
    w,f,bias,limit = FORMATS[name]
    k = 256//w
    mx = name.startswith('mx')
    half = name=='half_acc'
    def make(label, first, second=(), init=0, scale=(0,0), scale2=(0,0)):
        a,u = operand(name, first, scale)
        b,v = operand(name, second, scale2)
        # The selected sums fit binary64 exactly (at most 33 significant bits).
        return (label,struct.pack('<37I',*a,*b,output(name,init)),
                output(name,init+u),output(name,init+u+v))
    values = [0,1,2,3]
    if not bias:
        values = list(range(-(1<<(w-1)),1<<(w-1))) if w==4 else [-128,-127,-64,-7,-1,0,1,3,7,63,126,127]
    else:
        values = sorted({sign*x for sign in (-1,1) for e in range(min(limit,10)+1)
                         for x in [2**e,2**e+2**max(0,e-f)]})
    for i,x in enumerate(values):
        for j,y in enumerate(values):
            yield make(f'product/{x}/{y}',[((i*len(values)+j)%k,x,y)])
    if not bias:
        yield make('signed_extreme',[(h,values[0],values[0]) for h in range(k)])
    for t in range(min(30,2*limit if not mx else 30)+1):
        big = (2**(t//2),2**(t-t//2))
        if mx:
            big = (1,1)
        for sign in (1,-1):
            for count in (1,3):
                for order in ('front','back'):
                    h = 0 if order=='front' else k-1
                    small = [(k-1-i if h==0 else i,sign,1) for i in range(count)]
                    head = [(h,*big)]
                    label = f'{order}/{sign}/{count}/{t}'
                    if not mx or name=='mx4':
                        scale = ((t,0) if h==0 else (0,t)) if mx else (0,0)
                        yield make('within/'+label,head+small,scale=scale)
                    pair = [head,small]
                    scales = [(t,t) if mx else (0,0),(0,0)]
                    if h:
                        pair.reverse()
                        scales.reverse()
                    yield make('across/'+label,*pair,scale=scales[0],scale2=scales[1])
    if not bias:
        return
    if name=='mx8':
        for t in range(17):
            x,y = 2**(t//2),2**(t-t//2)
            for sign in (1,-1):
                for order,h in [('front',0),('back',k-1)]:
                    yield make(f'within/{order}/{sign}/1/{t}',[(h,x,y),(k-1-h,sign,1)])
    # E4M3 cannot form 2^24 directly. Scale both terms by 2^-14.
    if name in ('e4m3','mx8'):
        for t in range(31):
            u = (t-14)//2
            for order,h in [('front',0),('back',k-1)]:
                for sign in (1,-1):
                    head = [(h,2**u,2**(t-14-u))]
                    tail = [(k-1-h,sign*2**-7,2**-7)]
                    label = f'{order}/{sign}/1/{t}'
                    yield make('normalized_within/'+label,head+tail)
                    pair = (tail,head) if h else (head,tail)
                    yield make('normalized_across/'+label,*pair)
    # Add exactly half an output ulp to an even or odd significand.
    # Match the midpoint to each input's dynamic range by moving the exponent.
    p = 11 if half else 24
    for sign in (1,-1):
        for odd in (0,1):
            init = sign*(2**p+2*odd)
            yield make(f'tie/{sign}/{odd}',[(0,sign,1)],init=init)
    tiny = math.ldexp(1,1-bias-f)
    yield make('sub_input',[(0,tiny,1)])
    if half:
        yield make('sub_output',[(0,2**-14,0.5)])
        yield make('overflow',[(0,2**15,2)])
    elif name in ('bf16','tf32'):
        yield make('sub_output',[(0,2**-126,0.5)])
    elif mx:
        yield make('sub_output',[(0,1,1)],scale=(-127,-127))
    yield make('sub_accumulator',[],init=2**(-24 if half else -149))
    if mx:
        for t in range(31):
            yield make(f'scaled/{t}',[(0,1,1)],[(0,1,1)],scale=(t,t))
        yield make('same_scale',[(0,2,3),(k-1,1,1)],scale=(2,2))
