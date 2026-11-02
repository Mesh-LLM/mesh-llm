import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1])
q = db.execute
names = dict(q("select id,value from StringIds"))
# kernels with launch correlation
ks = q("select start,end,shortName,correlationId,graphId,streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
cps = q("select start,end,copyKind,correlationId,bytes,streamId from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
rts = q("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()
rt_by_corr = {r[3]: r for r in rts}
import bisect
rt_starts = [r[0] for r in rts]
dev = sorted([(k[0], k[1], 'K:' + names[k[2]], k[3], k[4]) for k in ks] + [(c[0], c[1], 'C%d:%dB' % (c[2], c[4]), c[3], None) for c in cps])
out = []
n = 0
for i, (s, e, nm, corr, g) in enumerate(dev):
    if nm.endswith('native_mtp_proposal_token') and i + 1 < len(dev):
        j = i + 1
        while j < len(dev) and not (dev[j][2].startswith('K:') and (dev[j][4] or 'proposal_token' in dev[j][2])):
            j += 1
        if j >= len(dev) or 'proposal_token' in dev[j][2]:
            continue
        nxt = dev[j]
        if not ('embedding' in nxt[2]):
            continue
        gap = nxt[0] - e
        # host calls between the launch of the proposal kernel and the graph launch
        lr = rt_by_corr.get(corr)
        nr = rt_by_corr.get(nxt[3])
        n += 1
        if n in (2, 40, 70):
            print('--- gap %.2f us; device items between:' % (gap / 1e3))
            for d in dev[i + 1:j + 1]:
                print('   dev %+9.2f us %s' % ((d[0] - e) / 1e3, d[2]))
            if lr and nr:
                a = bisect.bisect_left(rt_starts, lr[0])
                b = bisect.bisect_right(rt_starts, nr[1])
                for r in rts[a:b][-14:]:
                    if r[4] != lr[4]:
                        continue
                    print('   host %+9.2f..%+9.2f us %s' % ((r[0] - e) / 1e3, (r[1] - e) / 1e3, names[r[2]]))
        out.append(gap)
print('count', len(out), 'mean us', sum(out) / len(out) / 1e3)
out.sort()
print('quantiles', [round(out[int(p*(len(out)-1))]/1e3,1) for p in (0,0.1,0.25,0.5,0.75,0.9,0.95,1)])
print('sum excluding >1ms per gap count', sum(x for x in out if x<1e6)/1e3, len([x for x in out if x<1e6]))
