# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

"""Tests for converters."""

import base64
import datetime
import json
import lzma
import marshal
import pickle

import pyglove as pg
from vizier import pyvizier as vz
from vizier._src.pyglove import constants
from vizier._src.pyglove import converters

from absl.testing import absltest
from absl.testing import parameterized


_PICKLE_PROBE_CALLS: list[str] = []
_FUNCTOR_PROBE_CALLS: list[str] = []


def _record_pickle_probe() -> str:
  _PICKLE_PROBE_CALLS.append('executed')
  return 'pwned'


class _PickleGadget:

  def __reduce__(self):
    return (_record_pickle_probe, ())


@pg.members([('x', pg.typing.Int(default=1))])
class _RegisteredSymbolicConfig(pg.Object):
  pass


@pg.functor([('x', pg.typing.Int(default=1), 'Test value.')])
def _registered_probe_functor(x: int = 1) -> int:
  _FUNCTOR_PROBE_CALLS.append(f'called:{x}')
  return x


def _opaque_pickle_json_dict() -> dict[str, str]:
  encoded = base64.encodebytes(pickle.dumps(_PickleGadget())).decode('utf-8')
  return {
      '_type': 'pyglove.core.utils.json_conversion._OpaqueObject',
      'value': encoded,
  }


def _marshal_function_json_dict() -> dict[str, object]:
  code_b64 = base64.encodebytes(
      marshal.dumps((lambda: 'MANTIS').__code__)
  ).decode('utf-8')
  return {
      '_type': 'function',
      'name': 'x.<lambda>',
      'code': code_b64,
      'defaults': None,
  }


def _compress_json_dict(payload: object) -> str:
  return base64.b64encode(
      lzma.compress(json.dumps(payload).encode('utf-8'))
  ).decode('ascii')


class VizierCreatedSearchSpaceTest(parameterized.TestCase):
  """Tests for search space created from vz.SearchSpace."""

  def _search_space(self) -> vz.SearchSpace:
    ss = vz.SearchSpace()
    root = ss.root
    root.add_float_param('double', -1., 1.)
    root.add_int_param('int', 2, 4)
    root.add_discrete_param('discrete_int', (-2, 4, 7, 8))
    root.add_discrete_param('discrete_double', (-2.1, 4.1, 7.1, 8.1))
    root.add_categorical_param('categorical', ('a', 'b', 'c'))
    return ss

  def test_dna_spec(self):
    vc = converters.VizierConverter.from_problem(
        vz.ProblemStatement(self._search_space()))
    self.assertLen(vc.dna_spec, 5)
    self.assertNotEmpty(
        vc.problem.metadata.ns(constants.METADATA_NAMESPACE)[
            constants.STUDY_METADATA_KEY_DNA_SPEC])
    self.assertEqual(
        vc.problem.metadata.ns(constants.METADATA_NAMESPACE)[
            constants.STUDY_METADATA_KEY_USES_EXTERNAL_DNA_SPEC
        ],
        'false',
    )

  def test_dna_to_trial(self):
    vc = converters.VizierConverter.from_problem(
        vz.ProblemStatement(self._search_space()))
    self.assertDictEqual(
        vc.to_trial(vc.dna_spec.first_dna(),
                    fallback='raise_error').parameters.as_dict(), {
                        'double': -1,
                        'int': 2,
                        'discrete_int': -2,
                        'discrete_double': -2.1,
                        'categorical': 'a'
                    })

  def test_vizier_trial_to_tuner_trial(self):
    vc = converters.VizierConverter.from_problem(
        vz.ProblemStatement(self._search_space())
    )
    trial = vz.Trial()
    trial.id = 1
    trial.description = 'A test trial'
    trial.parameters['double'] = -0.5
    trial.parameters['int'] = 3
    trial.parameters['discrete_int'] = 7
    trial.parameters['discrete_double'] = 4.1
    trial.parameters['categorical'] = 'a'
    self.assertEqual(
        vc.to_tuner_trial(trial),
        pg.tuning.Trial(
            id=1,
            description=trial.description,
            dna=pg.DNA([-0.5, 1, 2, 1, 0]),
            related_links={},
            measurements=[],
            final_measurement=None,
            status='PENDING',
            created_time=int(  # pylint: disable=g-long-ternary
                trial.creation_time.replace(
                    tzinfo=datetime.timezone.utc
                ).timestamp()
            )
            if trial.creation_time
            else None,
            completed_time=None,
        ),
    )

  @parameterized.parameters((7, None), (7.0, 'pyglove'))
  def test_trial_to_dna(self, discrete_int_value, metadata_ns):
    vc = converters.VizierConverter.from_problem(
        vz.ProblemStatement(search_space=self._search_space()))
    trial = vz.Trial()
    trial.parameters['double'] = -.5
    trial.parameters['int'] = 3
    trial.parameters['discrete_int'] = discrete_int_value
    trial.parameters['discrete_double'] = 4.1
    trial.parameters['categorical'] = 'a'

    metadata = trial.metadata.ns(metadata_ns) if metadata_ns else trial.metadata
    metadata[constants.TRIAL_METADATA_KEY_DNA_METADATA] = '{"log_prob": 1.0}'
    dna = vc.to_dna(trial)
    self.assertEqual(dna, pg.DNA([-0.5, 1, 2, 1, 0]))
    self.assertEqual(dna.metadata, dict(log_prob=1.0))


class PyGloveCreatedSearchSpaceTest(parameterized.TestCase):
  """Tests for PyGlove created search space."""

  def _dna_spec(self) -> pg.DNASpec:

    class CustomTypeDecision(pg.hyper.CustomHyper):

      def custom_decode(self, dna):
        return dna.value

    search_space = pg.Dict(
        a=CustomTypeDecision(),
        b=pg.manyof(2, [0, 0, 2, 2]),
        x=pg.oneof([3, 2]),
        y=pg.floatv(0.1, 2.0),
        z=pg.oneof(['foo', 'bar']),
    )
    return pg.dna_spec(search_space)

  def test_search_space(self):
    vc = converters.VizierConverter.from_dna_spec(self._dna_spec())
    # Custom-type decision point `a` is not part of the search space.
    # But `b` has two decision points.
    self.assertLen(vc.search_space.parameters, 5)
    self.assertNotEmpty(
        vc.problem.metadata.ns(constants.METADATA_NAMESPACE)[
            constants.STUDY_METADATA_KEY_DNA_SPEC])
    self.assertEqual(
        vc.problem.metadata.ns(constants.METADATA_NAMESPACE)[
            constants.STUDY_METADATA_KEY_USES_EXTERNAL_DNA_SPEC
        ],
        'true',
    )

  def test_dna_to_trial(self):
    dna_spec = self._dna_spec()
    vc = converters.VizierConverter.from_dna_spec(dna_spec)
    dna = pg.DNA(['abc', [1, 2], 0, 0.5, 1], spec=dna_spec)
    trial = vc.to_trial(dna, fallback='raise_error')
    self.assertLen(trial.parameters, 5)
    self.assertEqual(trial.parameters['b[0]'], vz.ParameterValue('1/4 (0)'))
    self.assertEqual(trial.parameters['b[1]'], vz.ParameterValue('2/4 (2)'))
    self.assertEqual(trial.parameters['x'], vz.ParameterValue(3))
    self.assertEqual(trial.parameters['y'], vz.ParameterValue(0.5))
    self.assertEqual(trial.parameters['z'], vz.ParameterValue('1/2 (\'bar\')'))
    self.assertEqual(
        pg.from_json_str(
            trial.metadata.ns(constants.METADATA_NAMESPACE)  # pyrefly: ignore[bad-argument-type]
            [constants.TRIAL_METADATA_KEY_CUSTOM_TYPE_DECISIONS]), {'a': 'abc'})

  def test_trial_to_dna(self):
    vc = converters.VizierConverter.from_dna_spec(self._dna_spec())
    trial = vz.Trial()
    trial.parameters['x'] = 2.0
    trial.parameters['b[0]'] = '1/4 (0)'
    trial.parameters['b[1]'] = '2/4 (2)'
    trial.parameters['y'] = 0.5
    trial.parameters['z'] = '1/2 (\'bar\')'
    trial.metadata.ns(constants.METADATA_NAMESPACE)[
        constants.TRIAL_METADATA_KEY_CUSTOM_TYPE_DECISIONS] = pg.to_json_str(
            {'a': 'abc'})
    self.assertEqual(vc.to_dna(trial), pg.DNA(['abc', [1, 2], 1, 0.5, 1]))

  def test_dna_trial_conversion(self):
    dna_spec_str = (
        '/Td6WFoAAATm1rRGAgAhARYAAAB0L+Wj4DRRAd1dAD2Ih+dECUOcj7RXvfBPYS0OyzAc2w'
        '+PsBIJ1+EKYkDTqQ48R4Lre1bjAsSR5xLCA3KFq2tR8zHqH2SfrVoBUCrdm1gXQLM7PnGC'
        'z52uZFScSqVSvmJfgDEysdKpt//4+0S1c3hId0yS85IVlpXp68vfx+7pUOGCrns7aqQMnQ'
        'lU6+71UcejsPe7GyuCOnl1hRUMWBJ4TlvES+DZG5v9bDPB84v3vtEMuj3e6qGl67y1Un6F'
        '/P2g9qXeBt7DO2zcGdFjdJbkhdQBAFM/+5YsTXP7N5hy6Ih0FYlLUh0SoALlEwGfqyzR1D'
        'QSyZWoCYilaf67UqdgusN6+RSJ8CXOgNPcMZEUwCd1gvzqOKlqTKu4tELJWh/vhO4pWGmQ'
        'T/DC6xlS9/6s0o1nzYO5hOQwOXmZ7G+VTuxi7k267ALMIsn197fMQVnSjNCVCCr1vkheyV'
        'p9wLygytvhWS0lXtlzNGFQMB3z/62OC6A3dz4hM52CACxaHyjS3WtYOGNUDHoMGew0wiSj'
        '/OIAlJ7aQXaz5kXtH8OsfqXTOWecW0DnhtWtKg8nolR0rqU7y6uoPWX+7HQYnzdZDOeoSK'
        'ZtDCKMRUam52iceU9o+1o4SB6XtWsO3JkOQ+5ZTwZ6zgqQAAAAAAB4E+94/gOmcgAB+QPS'
        'aAAAVg3xfLHEZ/sCAAAAAARZWg=='
    )
    dna_spec = converters.restore_dna_spec(dna_spec_str)
    converter = converters.VizierConverter.from_dna_spec(dna_spec)
    dna = pg.DNA(
        [
            2,
            1,
            [3, 4],
            1,
            0,
            [4, 5],
            1,
            [1, 2],
            0,
            [2, 3],
            0,
            [0, 4],
            0,
            [1, 9],
            0,
            [2, 5],
            [4, 1, 3, 2, 0],
        ],
        spec=dna_spec,
    )
    trial = converter.to_trial(dna, fallback='raise_error')
    self.assertTrue(pg.eq(converter.to_dna(trial), dna))


class GetPyGloveMetadataTest(absltest.TestCase):

  def test_metadata_from_pyglove_namespace(self):
    """Tests getting metadata from PyGlove namespace."""
    t = vz.Trial()
    t.metadata.ns(constants.METADATA_NAMESPACE)['foo'] = '1.0'
    self.assertEqual(converters.get_pyglove_metadata(t), {'foo': 1.0})

  def test_metadata_from_empty_namespace(self):
    """Tests getting metadata from empty namespace."""
    t = vz.Trial()
    t.metadata['DNA_METADATA'] = '{"log_prob": 1.0}'
    t.metadata['should_exclude'] = 'abc'
    self.assertEqual(
        converters.get_pyglove_metadata(t), {'DNA_METADATA': {'log_prob': 1.0}}
    )


class MakeParameterConfigTest(absltest.TestCase):
  """Tests for make parameter configs from DNASpec."""

  def testScale(self):
    """Test scale type conversion."""
    self.assertEqual(converters.get_scale_type(None), vz.ScaleType.LINEAR)
    self.assertEqual(converters.get_scale_type('linear'), vz.ScaleType.LINEAR)
    self.assertEqual(converters.get_scale_type('log'), vz.ScaleType.LOG)
    self.assertEqual(
        converters.get_scale_type('rlog'), vz.ScaleType.REVERSE_LOG)
    with self.assertRaisesRegex(
        ValueError, 'Unsupported scale type'):
      converters.get_scale_type('unknown')

  def testHyperValueAsRoot(self):
    """Test using hyper value as search space root."""
    search_space = pg.oneof([1, 2])
    actual = converters.VizierConverter.from_dna_spec(
        pg.dna_spec(search_space)).search_space
    expected = vz.SearchSpace()
    expected.root.add_discrete_param('$', [1, 2])
    self.assertEqual(actual, expected)

  def testFlatSearchSpace(self):
    """Test flat search spaces."""

    class CustomDecisionPoint(pg.geno.CustomDecisionPoint):

      def custom_decode(self, dna):
        return dna.value

    search_space = pg.Dict(
        # custom decision point 'a' will not be inserted as a part of
        # parameter config.
        a=CustomDecisionPoint(),
        b=pg.oneof([2, 1]),
        x=pg.oneof([2, 2, 1]),
        y=[pg.floatv(1e-6, 1.0, scale='log')],
        z=pg.Dict(p=pg.manyof(2, ['foo', 'bar'])),
    )
    actual = converters.VizierConverter.from_dna_spec(
        pg.dna_spec(search_space)).search_space
    expected = vz.SearchSpace()
    root = expected.root
    # Feasible points of discrete params are sorted.
    root.add_discrete_param('b', [1, 2])
    root.add_categorical_param('x', ['0/3 (2)', '1/3 (2)', '2/3 (1)'])
    root.add_float_param('y[0]', 1e-6, 1.0, scale_type=vz.ScaleType.LOG)
    root.add_categorical_param('z.p[0]', ['0/2 (\'foo\')', '1/2 (\'bar\')'])
    root.add_categorical_param('z.p[1]', ['0/2 (\'foo\')', '1/2 (\'bar\')'])

    self.assertEqual(actual, expected)

  def testHierarchicalSearchSpace(self):
    """Test hierarchical search space."""
    search_space = pg.oneof([[pg.oneof([1, 2])],
                             pg.Dict(x=pg.floatv(0.1, 0.5)),
                             pg.manyof(2,
                                       [pg.oneof(['foo', 'bar']), True, False])
                            ])
    actual = converters.VizierConverter.from_dna_spec(
        pg.dna_spec(search_space)).search_space

    expected = vz.SearchSpace()
    root = expected.root
    categories = [
        '0/3 ([0: OneOf(candidates=[0: 1, 1: 2])])',
        '1/3 ({x=Float(min_value=0.1, max_value=0.5)})',
        ('2/3 (ManyOf(num_choices=2, candidates=[0: OneOf('
         'candidates=[0: \'foo\', 1: \'bar\']), 1: True, 2: False]))')
    ]
    dollar = root.add_categorical_param('$', categories)
    dollar.select_values([categories[0]]).add_discrete_param(
        '[=0/3][0]',
        [
            1,
            2,
        ],
    )
    dollar.select_values([categories[1]]).add_float_param(
        name='[=1/3].x',
        min_value=0.1,
        max_value=0.5,
        scale_type=vz.ScaleType.LINEAR,
    )

    branch2 = dollar.select_values([categories[2]])

    def _add_children(name):
      branch2.add_categorical_param(
          name,
          [
              '0/3 (OneOf(candidates=[0: \'foo\', 1: \'bar\']))', '1/3 (True)',
              '2/3 (False)'
          ],
      ).select_values(['0/3 (OneOf(candidates=[0: \'foo\', 1: \'bar\']))'
                      ]).add_categorical_param(
                          f'{name}[=0/3]',
                          [
                              '0/2 (\'foo\')',
                              '1/2 (\'bar\')',
                          ],
                      )

    _add_children('[=2/3][0]')
    _add_children('[=2/3][1]')
    self.assertEqual(
        expected, actual, msg=f'expected={expected}, actual={actual}')


class SafeDeserializationSecurityTest(parameterized.TestCase):
  """Tests hardened deserialization of untrusted Vizier metadata."""

  def setUp(self):
    super().setUp()
    _PICKLE_PROBE_CALLS.clear()
    _FUNCTOR_PROBE_CALLS.clear()

  @parameterized.named_parameters(
      dict(
          testcase_name='opaque_object_pickle',
          payload_fn=_opaque_pickle_json_dict,
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='marshal_bytecode_function',
          payload_fn=_marshal_function_json_dict,
          expected_error_regex='Disallowed callable/type symbol',
      ),
      dict(
          testcase_name='named_function_symbol',
          payload_fn=lambda: {'_type': 'function', 'name': 'os.getpid'},
          expected_error_regex='Disallowed callable/type symbol',
      ),
      dict(
          testcase_name='type_symbol',
          payload_fn=lambda: {'_type': 'type', 'name': 'os.PathLike'},
          expected_error_regex='Disallowed callable/type symbol',
      ),
      dict(
          testcase_name='method_symbol',
          payload_fn=lambda: {
              '_type': 'method',
              'name': 'collections.OrderedDict.fromkeys',
          },
          expected_error_regex='Disallowed callable/type symbol',
      ),
      dict(
          testcase_name='unregistered_auto_import_class',
          payload_fn=lambda: {'_type': 'urllib.parse.ParseResult'},
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='standalone_value_spec',
          payload_fn=lambda: {'_type': 'pyglove.typing.Int', 'default': 1},
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='value_spec_transform',
          payload_fn=lambda: {
              '_type': 'pyglove.typing.Int',
              'transform': {'_type': 'function', 'name': 'os.getpid'},
          },
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='unknown_object_proxy',
          payload_fn=lambda: {
              '_type': 'unknown_object',
              'type_name': 'pyglove.core.utils.json_conversion._OpaqueObject',
              'value': _opaque_pickle_json_dict()['value'],
          },
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='unknown_function_proxy',
          payload_fn=lambda: {
              '_type': 'unknown_function',
              'name': 'os.system',
          },
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='unknown_method_proxy',
          payload_fn=lambda: {
              '_type': 'unknown_method',
              'name': 'collections.OrderedDict.fromkeys',
          },
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='unknown_type_proxy',
          payload_fn=lambda: {
              '_type': 'unknown_type',
              'name': 'os.PathLike',
          },
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='non_string_type_marker',
          payload_fn=lambda: {'_type': 123},
          expected_error_regex='Invalid PyGlove _type',
      ),
      dict(
          testcase_name='shared_context_wrapped_function_gadget',
          payload_fn=lambda: {
              '__context__': {
                  'shared_objects': [_marshal_function_json_dict()]
              },
              '__root__': {'__ref__': 0},
          },
          expected_error_regex='Disallowed callable/type symbol',
      ),
      dict(
          testcase_name='shared_context_wrapped_opaque_pickle',
          payload_fn=lambda: {
              '__context__': {'shared_objects': [_opaque_pickle_json_dict()]},
              '__root__': {'__ref__': 0},
          },
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
  )
  def test_user_and_dna_metadata_sinks_reject_dangerous_gadgets(
      self, payload_fn, expected_error_regex
  ):
    payload_str = json.dumps(payload_fn())
    spec = pg.geno.space([pg.geno.floatv(0.0, 1.0, name='x')])
    conv = converters.VizierConverter.from_dna_spec(spec)

    trial = vz.Trial(parameters={'x': 0.5})
    trial.metadata.ns(constants.METADATA_NAMESPACE)['user_key'] = payload_str
    with self.assertRaisesRegex(ValueError, expected_error_regex):
      converters.get_pyglove_metadata(trial)

    problem = vz.ProblemStatement()
    problem.metadata.ns(constants.METADATA_NAMESPACE)['study_key'] = payload_str
    with self.assertRaisesRegex(ValueError, expected_error_regex):
      converters.get_pyglove_study_metadata(problem)

    trial_dna_meta = vz.Trial(parameters={'x': 0.5})
    trial_dna_meta.metadata.ns(constants.METADATA_NAMESPACE)[
        constants.TRIAL_METADATA_KEY_DNA_METADATA
    ] = payload_str
    with self.assertRaisesRegex(ValueError, expected_error_regex):
      conv.to_dna(trial_dna_meta)

    trial_global = vz.Trial(parameters={'x': 0.5})
    trial_global.metadata[constants.TRIAL_METADATA_KEY_DNA_METADATA] = (
        payload_str
    )
    with self.assertRaisesRegex(ValueError, expected_error_regex):
      converters.get_pyglove_metadata(trial_global)

    self.assertEmpty(_PICKLE_PROBE_CALLS)

  @parameterized.named_parameters(
      dict(
          testcase_name='opaque_object_pickle',
          payload_fn=_opaque_pickle_json_dict,
      ),
      dict(
          testcase_name='marshal_bytecode_function',
          payload_fn=_marshal_function_json_dict,
      ),
      dict(
          testcase_name='registered_non_dnaspec_symbolic_object',
          payload_fn=lambda: pg.to_json(_RegisteredSymbolicConfig(x=7)),
      ),
      dict(
          testcase_name='shared_context_wrapped_gadget',
          payload_fn=lambda: {
              '__context__': {
                  'shared_objects': [_marshal_function_json_dict()]
              },
              '__root__': {'__ref__': 0},
          },
      ),
  )
  def test_custom_type_decisions_rejects_all_type_revival(self, payload_fn):
    payload_str = json.dumps(payload_fn())
    spec = pg.geno.space([pg.geno.floatv(0.0, 1.0, name='x')])
    conv = converters.VizierConverter.from_dna_spec(spec)

    trial_custom = vz.Trial(parameters={'x': 0.5})
    trial_custom.metadata.ns(constants.METADATA_NAMESPACE)[
        constants.TRIAL_METADATA_KEY_CUSTOM_TYPE_DECISIONS
    ] = payload_str
    with self.assertRaisesRegex(
        ValueError, 'PyGlove _type revival .* is not allowed'
    ):
      conv.to_dna(trial_custom)

    trial_global = vz.Trial(parameters={'x': 0.5})
    trial_global.metadata[
        constants.TRIAL_METADATA_KEY_CUSTOM_TYPE_DECISIONS
    ] = payload_str
    with self.assertRaisesRegex(
        ValueError, 'PyGlove _type revival .* is not allowed'
    ):
      converters.get_pyglove_metadata(trial_global)

    self.assertEmpty(_PICKLE_PROBE_CALLS)

  def test_to_dna_rejects_non_dict_custom_decisions_and_dna_metadata(self):
    spec = pg.geno.space([pg.geno.floatv(0.0, 1.0, name='x')])
    conv = converters.VizierConverter.from_dna_spec(spec)

    trial_custom = vz.Trial(parameters={'x': 0.5})
    trial_custom.metadata.ns(constants.METADATA_NAMESPACE)[
        constants.TRIAL_METADATA_KEY_CUSTOM_TYPE_DECISIONS
    ] = '[1, 2, 3]'
    with self.assertRaisesRegex(
        ValueError, 'CUSTOM_TYPE_DECISIONS must deserialize to a dict'
    ):
      conv.to_dna(trial_custom)

    trial_dna_meta = vz.Trial(parameters={'x': 0.5})
    trial_dna_meta.metadata.ns(constants.METADATA_NAMESPACE)[
        constants.TRIAL_METADATA_KEY_DNA_METADATA
    ] = '[1, 2, 3]'
    with self.assertRaisesRegex(
        ValueError, 'DNA_METADATA must deserialize to a dict'
    ):
      conv.to_dna(trial_dna_meta)

  @parameterized.named_parameters(
      dict(
          testcase_name='opaque_object_pickle',
          payload_fn=_opaque_pickle_json_dict,
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='marshal_bytecode_function',
          payload_fn=_marshal_function_json_dict,
          expected_error_regex='Disallowed callable/type symbol',
      ),
      dict(
          testcase_name='registered_non_dnaspec_symbolic_object',
          payload_fn=lambda: pg.to_json(_RegisteredSymbolicConfig(x=7)),
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='shared_context_non_dnaspec_root_ref',
          payload_fn=lambda: {
              '__context__': {
                  'shared_objects': [pg.to_json(_RegisteredSymbolicConfig(x=7))]
              },
              '__root__': {'__ref__': 0},
          },
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='shared_context_root_with_type_and_ref',
          payload_fn=lambda: {
              '__context__': {
                  'shared_objects': [pg.to_json(_RegisteredSymbolicConfig(x=7))]
              },
              '__root__': {'_type': 'geno.Space', '__ref__': 0},
          },
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='plain_dict_with_symbolic_hints',
          payload_fn=lambda: {
              'hints': pg.to_json(_RegisteredSymbolicConfig(x=7)),
          },
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='nested_gadget_in_dnaspec_hints',
          payload_fn=lambda: {
              '_type': 'pyglove.generators.geno.Template',
              'location': '',
              'hints': _opaque_pickle_json_dict(),
              'elements': [],
          },
          expected_error_regex='Disallowed or unregistered PyGlove _type',
      ),
      dict(
          testcase_name='plain_non_dnaspec_json_primitive_list',
          payload_fn=lambda: [1, 2, 3],
          expected_error_regex='TUNER_DNA_SPEC must deserialize to pg.DNASpec',
      ),
  )
  def test_restore_dna_spec_and_from_problem_reject_disallowed_payloads(
      self, payload_fn, expected_error_regex
  ):
    compressed = _compress_json_dict(payload_fn())
    with self.assertRaisesRegex(ValueError, expected_error_regex):
      converters.restore_dna_spec(compressed)

    problem = vz.ProblemStatement()
    problem.metric_information.append(
        vz.MetricInformation('reward', goal=vz.ObjectiveMetricGoal.MAXIMIZE)
    )
    problem.metadata.ns(constants.METADATA_NAMESPACE)[
        constants.STUDY_METADATA_KEY_DNA_SPEC
    ] = compressed
    with self.assertRaisesRegex(ValueError, expected_error_regex):
      converters.VizierConverter.from_problem(problem)

    self.assertEmpty(_PICKLE_PROBE_CALLS)

  def test_uses_external_dna_spec_rejects_type_revival(self):
    spec = pg.geno.space([pg.geno.floatv(0.0, 1.0, name='x')])
    conv = converters.VizierConverter.from_dna_spec(spec)
    problem = conv.problem
    problem.metadata.ns(constants.METADATA_NAMESPACE)[
        constants.STUDY_METADATA_KEY_USES_EXTERNAL_DNA_SPEC
    ] = json.dumps(_opaque_pickle_json_dict())

    with self.assertRaisesRegex(
        ValueError, 'PyGlove _type revival .* is not allowed'
    ):
      converters.VizierConverter.from_problem(problem)
    self.assertEmpty(_PICKLE_PROBE_CALLS)

  def test_registered_symbolic_object_roundtrips_in_user_and_dna_metadata(self):
    cfg = _RegisteredSymbolicConfig(x=42)
    serialized = pg.to_json_str(cfg)

    trial = vz.Trial()
    trial.metadata.ns(constants.METADATA_NAMESPACE)['cfg'] = serialized
    self.assertEqual(converters.get_pyglove_metadata(trial), {'cfg': cfg})

    problem = vz.ProblemStatement()
    problem.metadata.ns(constants.METADATA_NAMESPACE)['cfg'] = serialized
    self.assertEqual(
        converters.get_pyglove_study_metadata(problem), pg.Dict(cfg=cfg)
    )

    spec = pg.geno.space([pg.geno.floatv(0.0, 1.0, name='x')])
    conv = converters.VizierConverter.from_dna_spec(spec)
    dna_with_symbolic_meta = pg.DNA(
        0.5, spec=spec, metadata={'parent': pg.DNA(0.25), 'cfg': cfg}
    )
    vz_trial = conv.to_trial(dna_with_symbolic_meta, fallback='raise_error')
    restored_dna = conv.to_dna(vz_trial)
    self.assertEqual(restored_dna.metadata.parent, pg.DNA(0.25))
    self.assertEqual(restored_dna.metadata.cfg, cfg)

  def test_auto_call_functors_disabled_during_deserialization(self):
    functor_json = pg.to_json_str(_registered_probe_functor(x=7))
    with pg.auto_call_functors(True):
      restored = converters.safe_from_json_str(
          functor_json, allow_symbolic=True
      )
    self.assertEmpty(_FUNCTOR_PROBE_CALLS)
    self.assertIsInstance(restored, pg.Functor)
    self.assertEqual(restored.x, 7)

  def test_primitives_only_preserves_pg_dict_tuples_and_int_keys(self):
    original = {'nested': (1, 'two'), 'int_map': {7: 'seven'}}
    serialized = pg.to_json_str(original)
    restored = converters.safe_from_json_str(serialized, allow_symbolic=False)
    self.assertIsInstance(restored, pg.Dict)
    self.assertEqual(restored.nested, (1, 'two'))
    self.assertEqual(restored.int_map[7], 'seven')

  def test_restore_dna_spec_roundtrips_inline_symbolic_hint(self):
    inline_hint = _RegisteredSymbolicConfig(x=3)
    spec = pg.geno.space([
        pg.geno.floatv(0.0, 1.0, name='z', hints=inline_hint),
    ])
    compressed = converters._to_json_str_compressed(spec)
    restored = converters.restore_dna_spec(compressed)
    self.assertTrue(pg.eq(restored, spec))
    self.assertEqual(restored.elements[0].hints, inline_hint)

  def test_restore_dna_spec_roundtrips_shared_symbolic_hints(self):
    if not hasattr(pg.JSONConvertible, 'CONTEXT_KEY'):
      self.skipTest('PyGlove version does not support JSONConversionContext.')
    shared_hint = _RegisteredSymbolicConfig(x=9)
    spec = pg.geno.space([
        pg.geno.floatv(0.0, 1.0, name='x', hints=pg.Ref(shared_hint)),
        pg.geno.floatv(0.0, 1.0, name='y', hints=pg.Ref(shared_hint)),
    ])
    serialized_json = pg.to_json(spec)
    self.assertIn(pg.JSONConvertible.CONTEXT_KEY, serialized_json)

    compressed = converters._to_json_str_compressed(spec)
    restored = converters.restore_dna_spec(compressed)
    self.assertIsInstance(restored, pg.geno.Space)
    self.assertLen(restored.elements, 2)
    self.assertEqual(restored.elements[0].hints, shared_hint)
    self.assertIs(restored.elements[0].hints, restored.elements[1].hints)

  def test_restore_dna_spec_accepts_legacy_geno_keys_and_custom_decision_point(
      self,
  ):
    legacy_spec = {
        '_type': 'geno.Space',
        'location': '',
        'hints': None,
        'elements': [
            {
                '_type': 'geno.Float',
                'location': 'lr',
                'name': 'lr',
                'min_value': 0.0,
                'max_value': 1.0,
                'scale': None,
                'hints': None,
            },
            {
                '_type': 'geno.CustomDecisionPoint',
                'location': 'prompt',
                'name': 'prompt',
                'hyper_type': 'custom_str',
                'hints': 'hint_str',
            },
        ],
    }
    restored = converters.restore_dna_spec(_compress_json_dict(legacy_spec))
    self.assertIsInstance(restored, pg.geno.Space)
    self.assertLen(restored.elements, 2)


if __name__ == '__main__':
  absltest.main()
