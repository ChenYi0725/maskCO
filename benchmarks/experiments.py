"""Declarative controlled cells for E1--E11; no model access to labels."""
import numpy as np
from .common import stream_seed
from .datasets import (adjacency, generate_graph, make_record, perturb, repair, greedy, local_search,
                       reference_tier, exact_mis)


def evaluation_records(config, records, experiment):
    """Prepared OOD cohorts do not silently expand the ID experiments."""
    return [r for r in records if r['split']==config.evaluation_split and
            (not r['generator_params'].get('benchmark_scope') or
             experiment in r['generator_params']['benchmark_scope'])]


def evaluation_cases(experiment, config, records, seed):
    base = evaluation_records(config, records, experiment)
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
                            unchanged = np.array_equal(changed, a)
                            new = make_record(changed,r['split'],r['family'],change_seed,
                                              dict(parent=r['graph_id'],mode=mode,rate=rate,locality=locality,update=update),
                                              config.exact_limit,config.reference_timeout,parent_id=r['graph_id'],
                                              reference=r['reference'] if unchanged else None,
                                              proven_optimal=r['proven_optimal'] if unchanged else False,
                                              reference_provenance=r['reference_provenance'] if unchanged else None,
                                              reference_solver=config.reference_solver,reference_cache=config.reference_cache or __import__('pathlib').Path(config.output)/'references')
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
    raise ValueError(f'No evaluation cells for {experiment}')


def context_cases(config, records, seed):
    for r in evaluation_records(config, records, 'E10'):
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
                from .reference_solver import conditional_reference
                reference_info = conditional_reference(a, initial, config)
                conditional_value = reference_info['value'] if reference_info else None
                yield dict(record=r,condition=dict(phase='context',kind=kind,retention=retention),initial=initial,
                           conditional_reference=conditional_value, conditional_reference_info=reference_info,
                           preserve_context=True,nfe_budget=max(config.nfe_budgets))
