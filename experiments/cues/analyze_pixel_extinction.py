#!/usr/bin/env python3
"""Analyze all six seeds and both test cues without outcome-based exclusion."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SEEDS = list(range(24, 30))
SCHEDULES = ('abrupt', 'linear')
VARIANTS = ('fixed_cs', 'pixel_change')
CUES = ('cs_plus', 'cs_minus')
PROTOCOLS = ('sr', 'reinstatement', 'rapid_reacq')
COLORS = {'fixed_cs': '#62666b', 'pixel_change': '#007f91'}
LABELS = {'fixed_cs': 'Fixed cue during extinction', 'pixel_change': 'Pixel change during extinction'}
TITLES = {'sr': 'Memory and recovery', 'reinstatement': 'Reminder and test',
          'rapid_reacq': 'Reinforced continuation'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    x = np.asarray(values, dtype=float)
    return {'mean': float(x.mean()), 'sample_sd': (float(x.std(ddof=1)) if len(x) > 1 else None),
            'min': float(x.min()), 'max': float(x.max()), 'n': len(x)}


def decorate(frame):
    frame = frame.copy()
    frame['existing_causes'] = frame.n_active + frame.split_now.astype(int)
    return frame


def band(ax, x, arrays, variant, step=False):
    a = np.stack(arrays)
    # The forced initial cause birth has no finite existing-vs-candidate gap.
    # Omit undefined plotting points rather than computing an SD of infinities.
    valid = np.isfinite(a).all(axis=0)
    mean, sd = np.full(a.shape[1], np.nan), np.full(a.shape[1], np.nan)
    mean[valid], sd[valid] = a[:, valid].mean(0), (a[:, valid].std(0, ddof=1) if len(a)>1 else np.full(valid.sum(), np.nan))
    kwargs = {'drawstyle': 'steps-post'} if step else {}
    ax.plot(x, mean, color=COLORS[variant], linestyle='-' if variant == 'fixed_cs' else '--',
            label=LABELS[variant], linewidth=1.8, **kwargs)
    ax.fill_between(x, mean-sd, mean+sd, color=COLORS[variant], alpha=.13,
                    step='post' if step else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument('--campaign', type=Path, default=root / 'runs/cues/pixel')
    p.add_argument('--control-root', type=Path, default=root / 'runs/cues/cause_specific')
    p.add_argument('--output-root', type=Path, default=root / 'outputs/cues/metrics/pixel')
    a = p.parse_args()
    seeds = a.seeds
    a.figure_root = a.output_root / "figures"
    a.figure_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((a.campaign / 'manifest.json').read_text())
    for relative, expected in manifest['source_sha256'].items():
        assert sha(root / relative) == expected
    assert sha(root / 'data/cs_features.pt') == manifest['retained_cache_sha256']
    train, frames, meta = {}, {}, {}
    train_rows, run_rows, paired_rows = [], [], []
    input_pairs = 0
    for seed in seeds:
        for schedule in SCHEDULES:
            base = a.campaign / 'runs' / f'seed{seed}' / schedule
            complete = json.loads((base/'complete.json').read_text())
            assert len(complete['paired_integrity']) == 6
            assert all(x['test_inputs_noise_shocks_and_delays_exact'] for x in complete['paired_integrity'])
            assert all(x['noise_shocks_delays_exact'] and x['first_preUS_freezing_exact']
                       for x in complete['test_cue_integrity'])
            input_pairs += len(complete['paired_integrity'])
            controls = a.control_root / 'training' / f'seed{seed}' / schedule
            training_dir = a.campaign / 'training' / f'seed{seed}' / schedule
            assert sha(controls / 'branch.pt') == complete['fixed_cue_checkpoint_sha256']
            assert sha(training_dir / 'branch.pt') == complete['training']['checkpoint_sha256']
            for variant in VARIANTS:
                csv = (controls / 'train_e0.csv' if variant == 'fixed_cs' else
                       a.campaign / 'training' / f'seed{seed}' / schedule / 'train_e0.csv')
                df = decorate(pd.read_csv(csv))
                assert len(df) == 1000 and np.isfinite(df.loss).all()
                train[(seed, schedule, variant)] = df
                ext = df[df.phase == df.phase.max()]
                splits = df.loc[df.split_now, 't'].astype(int).tolist()
                train_rows.append({'seed': seed, 'schedule': schedule, 'variant': variant,
                    'final_causes': int(df.existing_causes.iloc[-1]),
                    'noninitial_split_trials_one_based': json.dumps([x+1 for x in splits if x > 0]),
                    'extinction_final5_freezing': float(ext.freezing.tail(5).mean()),
                    'extinction_final5_avoidance_probability': float(ext.action_prob_avoid.tail(5).mean()),
                    'acquisition_final5_freezing': float(df[df.phase==0].freezing.tail(5).mean())})
                for cue in CUES:
                    for protocol in PROTOCOLS:
                        directory = base / variant / cue / protocol
                        m = json.loads((directory / 'metadata.json').read_text())
                        assert sha(directory/'test.csv') == m['csv_sha256']
                        df = decorate(pd.read_csv(directory/'test.csv'))
                        key = (seed, schedule, variant, cue, protocol)
                        frames[key], meta[key] = df, m
                        final_segment = df[df.phase == df.phase.max()]
                        qcols = [f'q_z_{k}' for k in range(m['initial_causes'], 8)]
                        df['new_cause_mass'] = df[qcols].sum(axis=1)
                        row = {'seed': seed, 'schedule': schedule, 'variant': variant,
                               'test_cue': cue, 'protocol': protocol,
                               'initial_causes': m['initial_causes'], 'final_causes': m['final_causes'],
                               'new_causes': m['final_causes']-m['initial_causes'],
                               'split_trials_one_based': json.dumps([x+1 for x in m['split_steps_zero_based']]),
                               'new_cause_mass_final5': float(df.new_cause_mass.tail(5).mean()),
                               'new_cause_mass_max': float(df.new_cause_mass.max()),
                               'new_cause_trials_mass_nonzero': int((df.new_cause_mass>0).sum()),
                               'new_cause_trials_mass_gt_half': int((df.new_cause_mass>.5).sum())}
                        for field in ('freezing', 'action_prob_avoid', 'avoid'):
                            row[field+'_onset5'] = float(final_segment[field].head(5).mean())
                            row[field+'_final10'] = float(final_segment[field].tail(10).mean())
                            row[field+'_branch_onset5'] = float(df[field].head(5).mean())
                            row[field+'_first_trial'] = float(df[field].iloc[0])
                        run_rows.append(row)
            for cue in CUES:
                for protocol in PROTOCOLS:
                    keys = [(seed,schedule,v,cue,protocol)for v in VARIANTS]
                    x, y = [frames[k]for k in keys]
                    mx, my = [meta[k]for k in keys]
                    row = {'seed':seed,'schedule':schedule,'test_cue':cue,'protocol':protocol,
                           'fixed_new_causes':mx['final_causes']-mx['initial_causes'],
                           'pixel_new_causes':my['final_causes']-my['initial_causes'],
                           'fixed_final_causes':mx['final_causes'],'pixel_final_causes':my['final_causes']}
                    for field in ('freezing','action_prob_avoid','avoid'):
                        row[field+'_max_abs_difference'] = float((y[field]-x[field]).abs().max())
                        row[field+'_onset5_difference'] = float(
                            y[y.phase==y.phase.max()][field].head(5).mean() -
                            x[x.phase==x.phase.max()][field].head(5).mean())
                    paired_rows.append(row)
    training = pd.DataFrame(train_rows)
    runs = pd.DataFrame(run_rows)
    paired = pd.DataFrame(paired_rows)
    training.to_csv(a.output_root/'training_metrics.csv',index=False)
    runs.to_csv(a.output_root/'run_metrics.csv',index=False)
    paired.to_csv(a.output_root/'paired_metrics.csv',index=False)
    training_summary=[]
    for (schedule,variant),df in training.groupby(['schedule','variant'],sort=False):
        training_summary.append({'schedule':schedule,'variant':variant,
            'final_cause_counts':df.final_causes.tolist(),
            'extinction_final5_freezing':stats(df.extinction_final5_freezing),
            'noninitial_split_trials_one_based':df.noninitial_split_trials_one_based.tolist()})
    cohorts=[]
    for (schedule,cue,protocol),df in paired.groupby(['schedule','test_cue','protocol'],sort=False):
        selected=runs[(runs.schedule==schedule)&(runs.test_cue==cue)&(runs.protocol==protocol)]
        cohorts.append({'schedule':schedule,'test_cue':cue,'protocol':protocol,
            'fixed_seeds_with_new_cause':int((df.fixed_new_causes>0).sum()),
            'pixel_seeds_with_new_cause':int((df.pixel_new_causes>0).sum()),
            'paired_freezing_onset5_difference':stats(df.freezing_onset5_difference),
            'paired_avoidance_probability_onset5_difference':stats(df.action_prob_avoid_onset5_difference),
            'arms':{variant:{field:stats(group[field]) for field in
                           ('freezing_onset5','action_prob_avoid_onset5','new_cause_mass_final5',
                            'new_cause_mass_max','new_cause_trials_mass_nonzero')}
                    for variant,group in selected.groupby('variant')}})
    paths=[]
    def save(fig,name):
        for suffix in ('png','svg'):
            path=a.figure_root/f'{name}.{suffix}'
            fig.savefig(path,dpi=160,bbox_inches='tight');paths.append(str(path.resolve()))
        plt.close(fig)

    # Training includes the full acquisition/extinction history.
    fig,axes=plt.subplots(5,2,figsize=(12,14),sharex=True,layout='constrained')
    t=np.arange(1,1001)
    for column,schedule in enumerate(SCHEDULES):
        axes[0,column].set_title(f'{schedule.capitalize()} shock-removal protocol')
        control=train[(seeds[0],schedule,'fixed_cs')]
        alpha=np.r_[np.zeros(150), np.ones(850) if schedule=='abrupt'else np.linspace(0,1,850)]
        axes[0,column].plot(t,alpha,color=COLORS['pixel_change'],label='Pixel CS-minus fraction')
        axes[0,column].plot(t,control.p_shock_env,color='0.15',linestyle=':',label='Shock probability (both arms)')
        axes[0,column].plot(t,np.zeros(1000),color=COLORS['fixed_cs'],label='Fixed CS-minus fraction')
        for variant in VARIANTS:
            for row,field in ((1,'existing_causes'),(2,'freezing'),(3,'action_prob_avoid'),(4,'split_gap_ema')):
                band(axes[row,column],t,[train[(seed,schedule,variant)][field].to_numpy()for seed in seeds],
                     variant,step=(row==1))
        for row in range(5):
            axes[row,column].axvline(150.5,color='#bb7337',linestyle=':',linewidth=1)
            axes[row,column].grid(alpha=.2)
        axes[1,column].yaxis.set_major_locator(MaxNLocator(integer=True))
        axes[1,column].set_ylim(.8, 2.2)
        axes[4,column].axhline(0,color='0.25',linewidth=.8)
        axes[4,column].set_xlabel('Observed training trial')
    for row,label in enumerate(('Cue fraction / shock probability','Existing causes','Freezing proxy',
                                'Avoidance probability','Accumulated splitting gap')):
        axes[row,0].set_ylabel(label)
    axes[0,0].legend(fontsize=8,loc='upper left')
    axes[2,0].legend(fontsize=8)
    fig.suptitle(f'Pixel changes during extinction\nSelected seeds {seeds}',fontsize=14)
    save(fig,'training')
    for cue in CUES:
        fig,axes=plt.subplots(4,3,figsize=(14,12),sharex='col')
        fig.subplots_adjust(left=.08,right=.99,bottom=.065,top=.87,hspace=.19,wspace=.20)
        for column,protocol in enumerate(PROTOCOLS):
            example=frames[(seeds[0],'abrupt','fixed_cs',cue,protocol)]
            x=np.arange(1,len(example)+1)
            gap_indices=np.flatnonzero(example.phase.diff().fillna(0).to_numpy()!=0)
            for row,(schedule,field) in enumerate((('abrupt','freezing'),('linear','freezing'),
                                                  ('abrupt','action_prob_avoid'),('linear','action_prob_avoid'))):
                ax=axes[row,column]
                for variant in VARIANTS:
                    band(ax,x,[frames[(seed,schedule,variant,cue,protocol)][field].to_numpy()for seed in seeds],variant)
                for index in gap_indices:
                    ax.axvline(index+.5,color='#bb7337',linestyle=':',linewidth=1)
                if protocol=='reinstatement': ax.axvspan(.5,15.5,color='#c5824c',alpha=.13)
                if protocol=='rapid_reacq': ax.axvspan(.5,len(x)+.5,color='#c5824c',alpha=.10)
                ax.set_ylim(-.12,1.12);ax.grid(alpha=.2)
                if column==0:
                    ax.set_ylabel(f'{schedule.capitalize()} extinction\n'+
                                  ('Freezing proxy'if field=='freezing'else'Avoidance probability'))
            axes[0,column].set_title(TITLES[protocol])
            axes[-1,column].set_xlabel('Post-extinction observed trial')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,.945),
                   ncol=2,fontsize=10,frameon=False)
        cue_label='CS+' if cue=='cs_plus' else 'CS−'
        fig.suptitle(f'Test cue {cue_label}: effect of pixel changes during extinction\n'
                     f'Selected seeds {seeds}; matched controls',fontsize=14,y=.995)
        save(fig,f'behavior_{cue}')
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    for row,cue in enumerate(CUES):
        for column,protocol in enumerate(PROTOCOLS):
            ax=axes[row,column]
            for schedule,marker in (('abrupt','o'),('linear','s')):
                offset=-.10 if schedule=='abrupt'else .10
                for seed in seeds:
                    values=[meta[(seed,schedule,variant,cue,protocol)]['final_causes']for variant in VARIANTS]
                    jitter=(seed-26.5)*.008
                    ax.plot(np.arange(2)+offset+jitter,values,color='0.75',linewidth=.7)
                    ax.scatter(np.arange(2)+offset+jitter,values,c=[COLORS[v]for v in VARIANTS],
                               marker=marker,s=20,label=schedule.capitalize()if seed==seeds[0] else None,zorder=3)
            ax.set_xticks([0,1],['Fixed cue','Pixel change'])
            ax.set_title(TITLES[protocol]);ax.grid(alpha=.2)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            if column==0:ax.set_ylabel(('CS+ test'if cue=='cs_plus'else'CS− test')+'\nFinal existing causes')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Final cause counts for both test cues\n'
                 'Circles: abrupt; squares: linear; lines pair seeds\n'
                 'Activation alone does not establish posterior use of the added cause',fontsize=12)
    save(fig,'test_cause_counts')
    summary={'status':'PASS','seeds':seeds,'fresh_pixel_training_runs':2*len(seeds),
             'reused_fixed_training_agents':2*len(seeds),'continuation_runs':len(runs),
             'new_pixel_continuations':12*len(seeds),'reused_fixed_continuations':12*len(seeds),
             'matched_input_pairs_verified':input_pairs,
             'uncertainty':'Arithmetic mean and sample SD across selected previously used seeds, not a confidence interval',
             'effect_direction':'Pixel-change extinction minus fixed-cue extinction, within seed and shock schedule',
             'readout_window':'First five trials of final continuation segment; for SR after long delay, for RI after reminders',
             'test_scope':manifest['test_scope'],'training':training_summary,'cohorts':cohorts,
             'figures':paths,'paper_test_cue':'cs_minus',
             'original_cache_and_control_checkpoints_unchanged':True}
    (a.output_root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(training.to_string(index=False),flush=True)
    print(paired.groupby(['schedule','test_cue','protocol']).agg(
        fixed_splits=('fixed_new_causes',lambda x:int((x>0).sum())),
        pixel_splits=('pixel_new_causes',lambda x:int((x>0).sum())),
        freezing_difference=('freezing_onset5_difference','mean')).to_string(),flush=True)


if __name__=='__main__':main()
