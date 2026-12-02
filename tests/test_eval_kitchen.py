import unittest

from eval_kitchen import summarize_task_completion


class TaskCompletionTest(unittest.TestCase):
    def test_multiple_wrong_and_no_completed_tasks(self):
        tasks = {'second': {'task_id': 2}, 'first': {'task_id': 0}}
        episodes = [
            dict(task_id=0, completed_task_ids=[0, 2]),
            dict(task_id=0, completed_task_ids=[2]),
            dict(task_id=2, completed_task_ids=[]),
            dict(task_id=2, completed_task_ids=[0]),
        ]
        result = summarize_task_completion(episodes, tasks)
        self.assertEqual(result['task_ids'], [0, 2])
        self.assertEqual(result['completion_rates'], [[0.5, 1.0], [0.5, 0.]])
        self.assertEqual(result['off_instruction_rates'], [1.0, 0.5])
        self.assertEqual(result['wrong_only_rates'], [0.5, 0.5])
