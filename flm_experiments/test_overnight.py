import json
import tempfile
import unittest
from pathlib import Path
from overnight import configurations, read_ranking


class OvernightTests(unittest.TestCase):
    def test_campaigns_and_independent_seeds(self):
        self.assertEqual([len(configurations(c)) for c in ('replication','long_steps','mixed')], [8,3,10])
        for c in configurations('replication'):
            self.assertTrue(set(range(c['seed'],c['seed']+c['samples'])).isdisjoint(range(1,1025)))
        mixed=configurations('mixed')
        for steps in (32,128):
            group=[c for c in mixed if c['steps']==steps]
            self.assertEqual([c['keep_count'] for c in group], [0,0,4,8,16])
            self.assertEqual(group[0]['method'],'none')
            self.assertEqual(group[1]['method'],'w4a16')

    def test_ranking_validation(self):
        rows=[dict(name=f'blocks.{i}.{s}',mean_kl=float(i)) for i in range(12)
              for s in ('attn_qkv','attn_out','mlp.0','mlp.2')]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'ranking.json'
            path.write_text(json.dumps(dict(seed=10001,ranking=rows)))
            self.assertEqual(len(read_ranking(path)),48)
            self.assertTrue(read_ranking(path)[0].startswith('blocks.11.'))
            path.write_text(json.dumps(dict(seed=1,ranking=rows)))
            with self.assertRaises(ValueError):
                read_ranking(path)
            path.write_text(json.dumps(dict(seed=10001,ranking=rows[:-1])))
            with self.assertRaises(ValueError):
                read_ranking(path)


if __name__=='__main__':
    unittest.main()
