#!/usr/bin/env python3
"""Minimal FLUKA preprocessor (#define/#if/#ifdef/#else/#elif/#endif/#undef) so the
active geometry of n_TOF's ntof.inp can be read. Writes the resolved input to stdout."""
import re, sys

def preprocess(lines):
    defs = {}
    out, stack = [], []          # stack of (active_here, any_taken)
    def active():
        return all(s[0] for s in stack)
    for ln in lines:
        s = ln.rstrip('\n')
        if s.startswith('#'):
            tok = s.split()
            d = tok[0]
            if d == '#define':
                if active():
                    defs[tok[1]] = tok[2] if len(tok) > 2 else '1'
            elif d == '#undef':
                if active():
                    defs.pop(tok[1], None)
            elif d in ('#if', '#ifdef'):
                arg = tok[1] if len(tok) > 1 else '0'
                val = (arg in defs) if not arg.lstrip('-').isdigit() else int(arg) != 0
                stack.append([val, val])
            elif d == '#ifndef':
                val = tok[1] not in defs
                stack.append([val, val])
            elif d == '#elif':
                arg = tok[1]
                val = (arg in defs) if not arg.isdigit() else int(arg) != 0
                stack[-1][0] = (not stack[-1][1]) and val
                stack[-1][1] |= val
            elif d == '#else':
                stack[-1][0] = not stack[-1][1]
                stack[-1][1] = True
            elif d == '#endif':
                stack.pop()
            continue
        if active():
            # substitute $NAME
            s = re.sub(r'\$(\w+)', lambda m: defs.get(m.group(1), m.group(0)), s)
            out.append(s)
    return out, defs

if __name__ == '__main__':
    out, defs = preprocess(open(sys.argv[1]).readlines())
    sys.stderr.write(str(defs) + '\n')
    print('\n'.join(out))
