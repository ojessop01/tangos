import numpy as np

from ... import core, relation_finding, temporary_halolist as thl
from .. import (
    BuiltinFunction,
    FixedInput,
    FixedNumericInput,
    MultiCalculation,
    StoredProperty,
)


def _find_progenitor_or_descendant(source_halos, property_proxy, property_criterion, strategy):
    if property_criterion != 'min' and property_criterion != 'max':
        raise ValueError("Property criterion must be either 'min' or 'max'")

    if len(source_halos) == 0:
        return []

    all_major_progs_strategy = strategy(source_halos)

    sources_for_each_value = all_major_progs_strategy.sources()

    all_major_progs = all_major_progs_strategy.all()
    property_calculation = MultiCalculation(property_proxy.name)

    # supplement_halo_query loads objects with incomplete property collections, so it needs a session of its own. Otherwise
    # the caller would be left with halos that seem to be missing their other properties (see calculate_over_objects).
    with core.Session() as session, \
         thl.temporary_halolist_table(session, [h.id for h in all_major_progs]) as tt:
        # the query has to explicitly include the source_id, otherwise the sqlalchemy dedup
        # process removes duplicates rows (e.g. if there are several null results, only the
        # first will be returned!)
        raw_query = thl.enumerated_halo_query(tt)
        query = property_calculation.supplement_halo_query(raw_query)
        values, = property_calculation.values([x[1] for x in query.all()])

    assert len(values) == len(all_major_progs) == len(sources_for_each_value)

    # eliminate all None values
    mask = np.asarray(values)!=None
    sources_for_each_value = np.asarray(sources_for_each_value)[mask]
    db_objects_for_each_value = np.asarray(all_major_progs, dtype=object)[mask]
    values = np.asarray(values)[mask]

    # now re-organize the values so that we have one per source
    values_per_source = {s: [] for s in range(len(source_halos))}
    objs_per_source = {s: [] for s in range(len(source_halos))}
    for source, value, obj in zip(sources_for_each_value, values, db_objects_for_each_value):
        values_per_source[source].append(value)
        objs_per_source[source].append(obj)

    results = []
    for s in range(len(source_halos)):
        vals = values_per_source[s]
        objs = objs_per_source[s]
        assert len(vals) == len(objs)
        if len(vals) == 0:
            results.append(None)
        else:
            try:
                if property_criterion == 'min':
                    index = np.argmin(vals)
                elif property_criterion == 'max':
                    index = np.argmax(vals)
                else:
                    assert False  # should not reach this point
                results.append(objs[index])
            except ValueError:
                results.append(None) # argmin/argmax of empty sequence -> no candidate results

    return results

@BuiltinFunction.register
def find_progenitor(source_halos, property_proxy, property_criterion):
   return _find_progenitor_or_descendant(source_halos, property_proxy, property_criterion,
                                         relation_finding.multi_source.MultiSourceAllMajorProgenitorsStrategy)


@BuiltinFunction.register
def find_descendant(source_halos, property_proxy, property_criterion):
   return _find_progenitor_or_descendant(source_halos, property_proxy, property_criterion,
                                         relation_finding.multi_source.MultiSourceAllMajorDescendantsStrategy)


find_progenitor.set_input_options(0, provide_proxy=True, assert_class = StoredProperty)
find_progenitor.set_input_options(1, provide_proxy=True, assert_class = FixedInput)

find_descendant.set_input_options(0, provide_proxy=True, assert_class = StoredProperty)
find_descendant.set_input_options(1, provide_proxy=True, assert_class = FixedInput)
