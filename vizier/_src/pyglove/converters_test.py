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
from unittest import mock
import pyglove as pg
from vizier import pyvizier as vz
from vizier._src.pyglove import constants
from vizier._src.pyglove import converters
from absl.testing import absltest
from absl.testing import parameterized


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


_OPAQUE_PICKLE_JSON = {
    '_type': 'pyglove.core.utils.json_conversion._OpaqueObject',
    'value': 'gASVBwAAAAAAAACMBGFhYWGULg==',
}


def _compress_json(payload) -> str:
  return base64.b64encode(
      lzma.compress(json.dumps(payload).encode('utf-8'))
  ).decode('ascii')


class _Hint(pg.Object):
  sample_size: int


class RestoreDnaSpecTest(parameterized.TestCase):
  """Tests for restoring DNASpec from untrusted compressed JSON."""

  def test_round_trips_dna_spec(self):
    dna_spec = pg.dna_spec(pg.Dict(x=pg.oneof([1, 2]), y=pg.floatv(0.1, 0.5)))
    restored = converters.restore_dna_spec(_compress_json(pg.to_json(dna_spec)))
    self.assertTrue(pg.eq(restored, dna_spec))

  def test_round_trips_dna_spec_with_symbolic_hints(self):
    dna_spec = pg.dna_spec(pg.oneof([1, 2], hints=_Hint(sample_size=2)))
    restored = converters.restore_dna_spec(_compress_json(pg.to_json(dna_spec)))
    self.assertTrue(pg.eq(restored, dna_spec))

  def test_rejects_non_dna_spec_root(self):
    with self.assertRaises(TypeError):
      converters.restore_dna_spec(
          _compress_json(pg.to_json(pg.geno.Random(seed=1)))
      )

  def test_rejects_plain_json_root(self):
    with self.assertRaisesRegex(TypeError, 'Expected pg.DNASpec'):
      converters.restore_dna_spec(_compress_json({'a': 1}))

  def test_rejects_opaque_pickle_in_hints(self):
    payload = pg.to_json(pg.dna_spec(pg.oneof([1, 2])))
    payload['hints'] = _OPAQUE_PICKLE_JSON
    with self.assertRaises(TypeError):
      converters.restore_dna_spec(_compress_json(payload))

  @parameterized.parameters(
      (_OPAQUE_PICKLE_JSON,), (pg.to_json(pg.geno.Random(seed=1)),)
  )
  def test_rejects_disallowed_shared_object(self, shared_object):
    payload = {
        '__context__': {'shared_objects': [shared_object]},
        '__root__': pg.to_json(pg.dna_spec(pg.oneof([1, 2]))),
    }
    with self.assertRaises(TypeError):
      converters.restore_dna_spec(_compress_json(payload))

  def test_rejects_shared_dna_spec_reference(self):
    payload = {
        '__context__': {
            'shared_objects': [pg.to_json(pg.dna_spec(pg.oneof([1, 2])))]
        },
        '__root__': {'__ref__': 0},
    }
    with self.assertRaisesRegex(TypeError, 'Shared object references'):
      converters.restore_dna_spec(_compress_json(payload))

  def test_rejects_nested_shared_references(self):
    depth = 4
    shared_objects = [[0, 0]] + [
        [{'__ref__': i - 1}, {'__ref__': i - 1}] for i in range(1, depth)
    ]
    root = pg.to_json(pg.dna_spec(pg.oneof([1, 2])))
    root['hints'] = {'__ref__': depth - 1}
    payload = {
        '__context__': {'shared_objects': shared_objects},
        '__root__': root,
    }
    with self.assertRaisesRegex(TypeError, 'Shared object references'):
      converters.restore_dna_spec(_compress_json(payload))

  def test_rejects_decompressed_size_over_limit(self):
    compressed = _compress_json(pg.to_json(pg.dna_spec(pg.oneof([1, 2]))))
    with mock.patch.object(converters, '_MAX_DECOMPRESSED_DNA_SPEC_BYTES', 16):
      with self.assertRaisesRegex(ValueError, 'exceeds size limit'):
        converters.restore_dna_spec(compressed)

  def test_rejects_decompressor_memory_over_limit(self):
    stream = lzma.compress(
        json.dumps(pg.to_json(pg.dna_spec(pg.oneof([1, 2])))).encode('utf-8'),
        format=lzma.FORMAT_XZ,
        filters=[{'id': lzma.FILTER_LZMA2, 'dict_size': 1 << 28}],
    )
    with self.assertRaisesRegex(ValueError, 'exceeds size limit'):
      converters.restore_dna_spec(base64.b64encode(stream).decode('ascii'))

  def test_rejects_trailing_data(self):
    stream = lzma.compress(
        json.dumps(pg.to_json(pg.dna_spec(pg.oneof([1, 2])))).encode('utf-8')
    )
    with self.assertRaisesRegex(ValueError, 'malformed'):
      converters.restore_dna_spec(
          base64.b64encode(stream + stream).decode('ascii')
      )


class UntrustedMetadataTest(absltest.TestCase):
  """Tests for restoring untrusted PyGlove metadata."""

  def test_dna_metadata_keeps_nested_dna(self):
    trial = vz.Trial()
    dna_metadata = {'parent': pg.DNA([0, 1])}
    trial.metadata[constants.TRIAL_METADATA_KEY_DNA_METADATA] = pg.to_json_str(
        dna_metadata
    )
    self.assertEqual(
        converters.get_pyglove_metadata(trial),
        {constants.TRIAL_METADATA_KEY_DNA_METADATA: dna_metadata},
    )

  def test_dna_metadata_rejects_opaque_pickle(self):
    trial = vz.Trial()
    trial.metadata[constants.TRIAL_METADATA_KEY_DNA_METADATA] = json.dumps(
        _OPAQUE_PICKLE_JSON
    )
    with self.assertRaises(TypeError):
      converters.get_pyglove_metadata(trial)

  def test_custom_trial_metadata_keeps_symbolic_values(self):
    trial = vz.Trial()
    algorithm = pg.geno.Random(seed=1)
    trial.metadata.ns(constants.METADATA_NAMESPACE)['algorithm'] = (
        pg.to_json_str(algorithm)
    )
    self.assertEqual(
        converters.get_pyglove_metadata(trial), {'algorithm': algorithm}
    )

  def test_custom_trial_metadata_rejects_opaque_pickle(self):
    trial = vz.Trial()
    trial.metadata.ns(constants.METADATA_NAMESPACE)['foo'] = json.dumps(
        _OPAQUE_PICKLE_JSON
    )
    with self.assertRaises(TypeError):
      converters.get_pyglove_metadata(trial)

  def test_study_metadata_keeps_symbolic_values(self):
    problem = vz.ProblemStatement()
    algorithm = pg.geno.Random(seed=1)
    problem.metadata.ns(constants.METADATA_NAMESPACE)['algorithm'] = (
        pg.to_json_str(algorithm)
    )
    self.assertEqual(
        converters.get_pyglove_study_metadata(problem),
        pg.Dict(algorithm=algorithm),
    )

  def test_study_metadata_rejects_opaque_pickle(self):
    problem = vz.ProblemStatement()
    problem.metadata.ns(constants.METADATA_NAMESPACE)['foo'] = json.dumps(
        _OPAQUE_PICKLE_JSON
    )
    with self.assertRaises(TypeError):
      converters.get_pyglove_study_metadata(problem)


class ToDnaUntrustedMetadataTest(parameterized.TestCase):
  """Tests for `VizierConverter.to_dna` with untrusted trial metadata."""

  def _trial(self, metadata_key: str, metadata_value: str) -> vz.Trial:
    trial = vz.Trial()
    trial.parameters['x'] = 1
    trial.metadata.ns(constants.METADATA_NAMESPACE)[
        metadata_key
    ] = metadata_value
    return trial

  def _converter(self) -> converters.VizierConverter:
    return converters.VizierConverter.from_dna_spec(
        pg.dna_spec(pg.Dict(x=pg.oneof([1, 2])))
    )

  @parameterized.parameters(
      (
          constants.TRIAL_METADATA_KEY_CUSTOM_TYPE_DECISIONS,
          pg.to_json_str({'a': pg.geno.Random(seed=1)}),
      ),
      (
          constants.TRIAL_METADATA_KEY_DNA_METADATA,
          json.dumps({'a': _OPAQUE_PICKLE_JSON}),
      ),
  )
  def test_rejects_disallowed_payload(self, metadata_key, metadata_value):
    with self.assertRaises(TypeError):
      self._converter().to_dna(self._trial(metadata_key, metadata_value))

  def test_keeps_nested_dna_in_dna_metadata(self):
    trial = self._trial(
        constants.TRIAL_METADATA_KEY_DNA_METADATA,
        pg.to_json_str({'parent': pg.DNA(0)}),
    )
    self.assertEqual(
        self._converter().to_dna(trial).metadata, {'parent': pg.DNA(0)}
    )


if __name__ == '__main__':
  absltest.main()
