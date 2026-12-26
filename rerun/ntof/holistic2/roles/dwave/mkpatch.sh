cd /media/ucla/work/ntof_pass2/holistic2/dwave/patchwork; find . -name __pycache__ -prune -exec rm -r {} + 2>/dev/null
diff -ru -N a b | sed -e 's#^diff -ru -N a/\(.*\) b/.*#diff --git a/\1 b/\1#' -e 's#^\(---\|+++\) \(\S*\)\t.*#\1 \2#' > /tmp/lc.patch
python3 - <<'P'
import re,os
s=open('/tmp/lc.patch').read(); out=[]
for b in re.split(r'(?m)^(?=diff --git )',s):
    m=re.match(r'diff --git a/(\S+) b/',b)
    if m and not os.path.exists('a/'+m[1]): b=b.replace('\n--- a/'+m[1],'\nnew file mode 100644\n--- /dev/null',1)
    out.append(b)
open('../live_cm.patch','w').write(''.join(out))
P
cd /home/dylan/PycharmProjects/nTof_x17 && git apply --check /media/ucla/work/ntof_pass2/holistic2/dwave/live_cm.patch && git apply --stat /media/ucla/work/ntof_pass2/holistic2/dwave/live_cm.patch
