import unittest
from unittest import mock

from omegaconf import OmegaConf

from zprl.common.task_language import resolve_task_language_shape


class TaskLanguageShapeTest(unittest.TestCase):
    def test_shape_propagation_before_and_after_interpolation_resolution(self):
        for resolve_first in (False, True):
            cfg = OmegaConf.create({
                'task': {
                    'lang_model': 'clip', 'language': {'embedding_dir': 'cache'},
                    'tasks': {'task': {'task_id': 0}},
                    'shape_meta': {'obs': {'lang_emb': {'shape': [None]},
                                           'robot_qpos': {'shape': [9]}},
                                   'action': {'shape': [9]}},
                    'dataset': {'shape_meta': '${task.shape_meta}'},
                    'env_runner': {'shape_meta': '${task.shape_meta}'}},
                'shape_meta': '${task.shape_meta}',
                'policy': {'shape_meta': '${shape_meta}',
                           'obs_encoder': {'shape_meta': '${shape_meta}'}}})
            if resolve_first:
                OmegaConf.resolve(cfg)
            with mock.patch('zprl.common.task_language.load_task_language',
                            return_value=({}, {'embedding_dim': 512})) as read:
                resolve_task_language_shape(cfg)
            read.assert_called_once()
            for path in ('task.shape_meta', 'shape_meta', 'policy.shape_meta',
                         'policy.obs_encoder.shape_meta', 'task.dataset.shape_meta',
                         'task.env_runner.shape_meta'):
                shape = OmegaConf.select(cfg, path)
                self.assertEqual(list(shape.obs.lang_emb.shape), [512])
                self.assertEqual(list(shape.obs.robot_qpos.shape), [9])
                self.assertEqual(list(shape.action.shape), [9])

    def test_tasks_without_language_are_unchanged(self):
        cfg = OmegaConf.create({'task': {'name': 'square_image'}})
        with mock.patch('zprl.common.task_language.load_task_language') as read:
            resolve_task_language_shape(cfg)
        read.assert_not_called()
        self.assertEqual(OmegaConf.to_container(cfg), {'task': {'name': 'square_image'}})


if __name__ == '__main__':
    unittest.main()
