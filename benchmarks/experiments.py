"""Declarative controlled cells for E1--E11 and E13; no model access to labels."""
import numpy as np
from .common import stream_seed
from .datasets import (adjacency, generate_graph, make_record, perturb, repair, greedy, local_search,
                       reference_tier, exact_mis)


def evaluation_cases(experiment, config, records, seed):
    base = [r for r in records if r['split'] == config.evaluation_split]
    train_ns=[r['N'] for r in records if r['split']=='train']
    if experiment in ('E1','E4'):
        base=[r for r in base if r['family']==config.source_family and min(train_ns)<=r['N']<=max(train_ns)]
    budget = max(config.nfe_budgets)
    def cell(record, condition, initial=None, **kwargs):
        return dict(record=record, condition=condition, initial=initial, nfe_budget=budget, **kwargs)
    if experiment in ('E1','E4','E10'):
        for r in base:
            yield cell(r,dict(phase='quality'))
        return
    if experiment == 'E3':
        for r in base:
            a = adjacency(r)
            common = greedy(a,np.random.default_rng(stream_seed(seed,'common_initial',r['graph_id'])))
            for mode in config.perturbation_modes:
                for rate in config.perturbation_rates:
                    for locality in config.perturbation_locality:
                        current_graph = a
                        # G' depends only on parent/rate/mode/update, never on model outputs.
                        for update in range(config.update_stream):
                            change_seed = stream_seed(config.data_seed,'perturbation',[r['graph_id'],mode,rate,locality,update])
                            changed, info = perturb(current_graph,mode,rate,change_seed,locality,common)
                            new = make_record(changed,r['split'],r['family'],change_seed,
                                              dict(parent=r['graph_id'],mode=mode,rate=rate,locality=locality,update=update),
                                              config.exact_limit,config.reference_timeout,parent_id=r['graph_id'],
                                              reference_solver=config.reference_solver,reference_cache=__import__('pathlib').Path(config.output)/'references')
                            initial, repair_info = repair(changed,common,stream_seed(seed,'repair',new['graph_id']))
                            for start in ('cold','warm','stream','greedy_repair'):
                                yield cell(new,dict(mode=mode,rate=rate,locality=locality,update=update,start=start),
                                           initial=None if start=='cold' else initial,
                                           perturbation=info, repair=repair_info,
                                           original_initial=common.astype(int).tolist(), stream_id=f'{r["graph_id"]}-{mode}-{rate}-{locality}')
                            current_graph = changed
        return
    if experiment in ('E5','E6'):
        settings = [(n,'er',regime) for n in config.test_sizes for regime in ('expected_degree','fixed_p')] if experiment=='E5' else [(config.source_size,f,'matched_degree') for f in config.families]
        for n,family,regime in settings:
            provided=[r for r in base if r['N']==n and r['family']==family and
                      (experiment=='E6' or r['generator_params'].get('regime')==regime)]
            if provided:
                for r in provided:
                    yield cell(r,dict(N=n,family=family,regime=regime,degree_matched=abs(r['mean_degree']-config.expected_degree)<=config.degree_tolerance))
                continue
            if config.profile!='smoke':
                from .common import MissingReference
                raise MissingReference(f'{experiment}: need held-out {family} N={n} regime={regime} manifest with validated references; no large synthetic substitution')
            for i in range(config.test_graphs):
                ds = stream_seed(config.data_seed,'scale_distribution',[experiment,n,family,regime,i,config.evaluation_split])
                a,params = generate_graph(n,family,ds,config.expected_degree,
                                          probability=config.edge_probability if regime=='fixed_p' else None)
                r = make_record(a,config.evaluation_split,family,ds,params,config.exact_limit,config.reference_timeout)
                yield cell(r,dict(N=n,family=family,regime=regime,degree_matched=abs(r['mean_degree']-config.expected_degree)<=config.degree_tolerance))
        return
    if experiment == 'E8':
        for r in base:
            for mask in config.inference_masks:
                for nfe in config.nfe_budgets:
                    result = cell(r,dict(budget_type='nfe',budget=nfe,inference_mask=mask),inference_mask=mask)
                    result['nfe_budget'] = nfe
                    yield result
                for seconds in config.time_budgets:
                    result = cell(r,dict(budget_type='seconds',budget=seconds,inference_mask=mask),inference_mask=mask,seconds_budget=seconds)
                    result['nfe_budget'] = 10**9
                    yield result
                for count in config.candidate_budgets:
                    yield cell(r,dict(budget_type='candidates',budget=count,inference_mask=mask),
                               candidate_count=count,inference_mask=mask)
        return
    if experiment == 'E9':
        for r in base:
            a = adjacency(r)
            for kind in ('random_greedy','min_degree','local_search'):
                rng = np.random.default_rng(stream_seed(seed,'initial_quality',r['graph_id']))
                initial = greedy(a,rng,min_degree=kind!='random_greedy')
                if kind == 'local_search':
                    initial = local_search(a,initial,seed)
                for mask in config.inference_masks:
                    yield cell(r,dict(initial_quality=kind,inference_mask=mask),initial=initial,inference_mask=mask)
        return
    if experiment == 'E11':
        for r in base:
            for count in config.diversity_candidates:
                yield cell(r,dict(candidates=count),candidate_count=count)
        return
    if experiment == 'E13':
        for blocks in config.composition_blocks:
            for i in range(config.test_graphs):
                # Same block-generation RNG across patterns, different split/instances from source.
                ds = stream_seed(config.data_seed,'composition',[blocks,i,config.evaluation_split])
                for pattern in config.composition_patterns:
                    a,params = generate_graph(blocks*config.block_size,'composition',ds,pattern=pattern,
                                              block_size=config.block_size,blocks=blocks)
                    r = make_record(a,config.evaluation_split,'composition',ds,params,config.exact_limit,config.reference_timeout,
                                    reference_solver=config.reference_solver,reference_cache=__import__('pathlib').Path(config.output)/'references')
                    yield cell(r,dict(pattern=pattern,blocks=blocks,block_size=config.block_size,
                                      interpretation='composition_trained' if config.source_family=='composition' else 'structural_OOD_exploratory'))
        return
    raise ValueError(f'No evaluation cells for {experiment}')


def context_cases(config, records, seed):
    for r in records:
        if r['split'] != config.evaluation_split:
            continue
        a = adjacency(r)
        for kind in ('random','concentrated','alternative'):
            common = greedy(a,np.random.default_rng(stream_seed(seed,'context_initial',r['graph_id'])), min_degree=kind!='alternative')
            for retention in config.context_retention:
                ids = np.flatnonzero(common)
                count = int(np.floor(len(ids)*retention+.5))
                rng = np.random.default_rng(stream_seed(seed,'context',[r['graph_id'],kind,retention]))
                if kind == 'concentrated':
                    ids = np.sort(ids)
                else:
                    ids = rng.permutation(ids)
                initial = np.zeros(len(a),bool)
                initial[ids[:count]] = True
                conditional_value=None
                if len(a)<=config.exact_limit:
                    conditional, _ = exact_mis(a,initial,config.reference_timeout,config.exact_limit)
                    conditional_value=int(conditional.sum())
                yield dict(record=r,condition=dict(phase='context',kind=kind,retention=retention),initial=initial,
                           conditional_reference=conditional_value,preserve_context=True,nfe_budget=max(config.nfe_budgets))
