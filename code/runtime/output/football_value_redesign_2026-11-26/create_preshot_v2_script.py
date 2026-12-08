# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3

# PORTABLE_RUNTIME_ROOT_V1
from pathlib import Path as _PortablePath


def _portable_runtime_root():
    for _candidate in _PortablePath(__file__).resolve().parents:
        if (_candidate / "Group/IMPECT_Project_实施").is_dir() and (_candidate / "output").is_dir():
            return _candidate
    raise FileNotFoundError("Cannot find packaged code/runtime containing Group and output")


_PORTABLE_RUNTIME_ROOT_TEXT = str(_portable_runtime_root())
from pathlib import Path

root = Path(_PORTABLE_RUNTIME_ROOT_TEXT + "/output/football_value_redesign_2026-11-26")
s = (root / "prototype_tactical_style.py").read_text()
s = s.replace("style_prototype';OUT.mkdir", "style_preshot_v2';OUT.mkdir")
s = s.replace(
    "Full first-FT episodes are retrospective process objects, never causal treatments.",
    "First-SHOT-before-cutoff paths are retrospective initial-creation process objects, never pre-action treatments.",
)
s = s.replace(
    "'object':'frozen primary first-FT episode, full recorded PASS/DRIBBLE path; retrospective process classification'",
    "'object':'primary first-FT episode, only PASS/DRIBBLE strictly before first window SHOT; no-SHOT uses original window; arrival-at-SHOT separate'",
)
s = s.replace(
    "'eligibility':'original main + original cluster eligible + >=2 progression actions + >=1 within-same-local-chain consecutive pair; all other rows retained with explicit status'",
    "'eligibility':'original main retained; new qualification independently checks prefix completeness and every included action geometry/form/5-lane/depth/local membership; >=2 actions and >=1 same-local consecutive pair; original qualification is audit metadata only'",
)
s = s.replace(
    "'descriptive_limit':'Full episode includes future endpoint geometry and observed tempo. These inputs are not pre-action treatment assignments or causal/forecast features. Supply endpoints do not confirm reception.'",
    "'descriptive_limit':'First-SHOT prehistory includes future supply endpoint geometry and observed tempo within the initial process; no post-first-SHOT actions. Not a pre-action treatment or causal/forecast feature. Supply endpoints do not confirm reception.'",
)
s = s.replace(
    "for p in [PRE/'feature_table.jsonl.gz',PRE/'behavior_action_ledger.jsonl.gz']:",
    "for p in [PRE/'feature_table.jsonl.gz',PRE/'behavior_action_ledger.jsonl.gz',PRE/'episode_first_ft.jsonl.gz',BASE/'outputs/analysis_join_v0_1/shot_outcome.jsonl.gz']:",
)
a = s.index("allmeta={}; eligible={}")
b = s.index("features={};examples={};paircount={}", a)
s = (
    s[:a]
    + """allmeta={}; eligible={}; prefix_status={}; prefix_reasons={}; first_shot={}; original_n={}; original_elig={}
for f in rows(PRE/'feature_table.jsonl.gz'):
 if f['header_variant']=='primary' and f['main_observation_eligible']:allmeta[f['episode_id']]=f
shotindex={r['shot_id']:r['index'] for r in rows(BASE/'outputs/analysis_join_v0_1/shot_outcome.jsonl.gz')}
episodes={ep['episode_id']:ep for ep in rows(PRE/'episode_first_ft.jsonl.gz') if ep['episode_id'] in allmeta}
allacts=defaultdict(list)
for a in rows(PRE/'behavior_action_ledger.jsonl.gz'):
 if a['header_variant']=='primary' and a['episode_id'] in allmeta:allacts[a['episode_id']].append(a)
acts={}; allowed_lanes={'LEFT_WING','LEFT_HALF_SPACE','CENTER','RIGHT_HALF_SPACE','RIGHT_WING'}
for eid,f in allmeta.items():
 ep=episodes[eid]; stop=min((shotindex[sid] for sid in ep['window_shot_ids']),default=None);first_shot[eid]=stop
 aa=sorted((a for a in allacts[eid] if stop is None or a['index']<stop),key=lambda a:a['index']); original_n[eid]=f['denominators']['progression_actions'];original_elig[eid]=f['cluster_eligible'];n=len(aa);chains=defaultdict(list)
 for a in aa:chains[a['chain_id']].append(a)
 pairs=sum(max(0,len(ch)-1) for ch in chains.values()); reasons=[]
 if stop is None and not ep['window_followup_complete']:reasons.append('INITIAL_WINDOW_END_INCOMPLETE')
 for a in aa:
  if a['geometry'] is None:reasons.append('UNKNOWN_PREFIX_GEOMETRY')
  if a['start_lane'] not in allowed_lanes or a['end_lane'] not in allowed_lanes:reasons.append('UNKNOWN_PREFIX_LANE')
  if a['start_depth_rank'] is None or a['end_depth_rank'] is None:reasons.append('UNKNOWN_PREFIX_DEPTH')
  if a['form'] not in {'carry','ground','aerial','cross','header'}:reasons.append('UNKNOWN_PREFIX_FORM')
  if a['chain_id'] is None:reasons.append('UNKNOWN_PREFIX_CHAIN_MEMBERSHIP')
 if ep['first_ft_anchor_action_type']=='SHOT':status='ARRIVAL_AT_SHOT'
 elif reasons:status='INPUT_INCOMPLETE_OR_UNKNOWN'
 elif n==0:status='ZERO_ACTION_INITIAL_PROCESS'
 elif n==1:status='SIMPLE_ONE_ACTION_SEPARATE'
 elif pairs==0:status='MULTI_ACTION_BUT_NO_WITHIN_CHAIN_PAIR'
 else:status='ASSIGNED_EXPLORATORY_GEOMETRY'
 prefix_status[eid]=status;prefix_reasons[eid]=sorted(set(reasons));f['denominators']=dict(f['denominators']);f['denominators']['progression_actions']=n;f['denominators']['candidate_consecutive_progression_pairs']=pairs
 f['observed_span_s']=max((a['raw_time']-(ep['first_ft_strict_period_elapsed_s']+(10000 if ep['period_id']==2 else 0)) for a in aa),default=0.)
 if status=='ASSIGNED_EXPLORATORY_GEOMETRY':eligible[eid]=f;acts[eid]=aa
"""
    + s[b:]
)
a = s.index("comparison=[]")
b = s.index("assign=[]", a)
s = (
    s[:a]
    + """comparison=[]
for s in ids:
 common=np.array([i for i,eid in enumerate(ids[s]) if eid in old]);ol=np.array([old[ids[s][i]] for i in common]);sample_common=common[:min(2000,len(common))];base_labels=np.array([old[ids[s][i]] for i in sample_common])
 comparison.append({'split':s,'new_n':len(ids[s]),'original_baseline_available_n':len(common),'new_k':display,'ARI_vs_original_k2_on_common':float(adjusted_rand_score(ol,labels[display][s][common])),'original_k2_silhouette_in_new_feature_space':float(silhouette_score(z[s][sample_common],base_labels))})
"""
    + s[b:]
)
a = s.index("assign=[]")
b = s.index("gzwrite('episode_assignments.jsonl.gz',assign)", a)
s = (
    s[:a]
    + """assign=[]
posmaps={s:{eid:i for i,eid in enumerate(ids[s])} for s in ids}
for eid,f in sorted(allmeta.items()):
 status=prefix_status[eid];a={'episode_id':eid,'parent_id':f['parent_id'],'match_id':f['match_id'],'squad_id':f['squad_id'],'split':f['split'],'status':status,'reasons':prefix_reasons[eid],'action_count':f['denominators']['progression_actions'],'original_full_episode_action_count':original_n[eid],'original_cluster_eligible':original_elig[eid],'first_shot_index':first_shot[eid],'shot_at_arrival':episodes[eid]['first_ft_anchor_action_type']=='SHOT','legacy_k2':old.get(eid),'selected_qualified_k':selected,'display_k':display,'cluster_label':None,'all_candidate_labels':{}}
 if eid in features:
  pos=posmaps[f['split']][eid];a['cluster_label']=int(labels[display][f['split']][pos]);a['all_candidate_labels']={str(k):int(labels[k][f['split']][pos]) for k in labels}
 assign.append(a)
"""
    + s[b:]
)
s = s.replace("str(old[ids[s][j]])", "str(old.get(ids[s][j],'UNASSIGNED_OLD'))")
(root / "prototype_tactical_style_preshot_v2.py").write_text(s)
print(str(root / "prototype_tactical_style_preshot_v2.py"))
