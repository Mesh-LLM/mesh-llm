SELECT name,sql FROM sqlite_master WHERE type='table'
-- parameters: ();

SELECT a.start,a.end,a.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON a.nameId=s.id WHERE s.value='cuGraphLaunch' ORDER BY a.start
-- parameters: ();

SELECT s.value AS kernel,count(*) AS occurrences,sum(k.end-k.start)/1e6 AS gpu_ms,min(k.start) AS first_ns,max(k.end) AS last_ns FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN chosen g USING(correlationId) JOIN StringIds s ON k.demangledName=s.id GROUP BY s.value ORDER BY gpu_ms DESC
-- parameters: ();

SELECT g.correlationId,count(*) AS kernels,min(k.start) AS first_ns,max(k.end) AS last_ns,sum(k.end-k.start)/1e6 AS gpu_kernel_ms FROM chosen g JOIN CUPTI_ACTIVITY_KIND_KERNEL k USING(correlationId) GROUP BY g.correlationId ORDER BY first_ns
-- parameters: ();

SELECT start,end,correlationId,callchainId,api FROM (SELECT a.start,a.end,a.correlationId,a.callchainId,s.value AS api,row_number() OVER (PARTITION BY a.correlationId,s.value ORDER BY (a.end-a.start) DESC) AS occurrence FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON a.nameId=s.id WHERE a.start>=? AND a.start<=?) WHERE occurrence=1 ORDER BY start
-- parameters: (68277105737, 71893562751);

SELECT m.correlationId,m.start,m.end,m.bytes,m.copyKind,s.value AS api FROM CUPTI_ACTIVITY_KIND_MEMCPY m LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME a USING(correlationId) LEFT JOIN StringIds s ON a.nameId=s.id WHERE m.start>=? AND m.start<=? ORDER BY m.start
-- parameters: (68277105737, 71893562751);

SELECT s.value AS symbol,c.unresolved,count(*) AS frames FROM CUDA_CALLCHAINS c JOIN StringIds s ON c.symbol=s.id GROUP BY s.value,c.unresolved ORDER BY frames DESC LIMIT 40
-- parameters: ();

SELECT c.id,c.stackDepth,s.value AS symbol,c.unresolved FROM CUDA_CALLCHAINS c JOIN StringIds s ON c.symbol=s.id WHERE c.id=(SELECT callchainId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND callchainId IS NOT NULL ORDER BY start LIMIT 1) ORDER BY c.stackDepth
-- parameters: (68277105737,);

SELECT text FROM DIAGNOSTIC_EVENT
-- parameters: ();

SELECT a.correlationId,count(k.start) AS kernels,min(k.start) AS first_ns,max(k.end) AS last_ns FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON a.nameId=s.id LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL k USING(correlationId) WHERE s.value='cuGraphLaunch' GROUP BY a.correlationId ORDER BY a.start
-- parameters: ();
