from copy import deepcopy
from pathlib import Path
import unittest

from reading_priority.representation_inclusion.config import (
    RepresentationError, load_config, protocol_defaults, validate_config)
from reading_priority.representation_inclusion.protocol import require_outer_choices, seal


class RepresentationConfigTests(unittest.TestCase):
    def test_checked_in_config_matches_closed_protocol(self):
        self.assertEqual(load_config(Path('experiments/representations.json'))[0], protocol_defaults())

    def test_rejects_unplanned_scientific_variants(self):
        mutations = [
            ('registry', 'E', {}), ('head', 'C', 10), ('head', 'class_weight', 'balanced'),
            ('gain', 'alpha', 2), ('policy', 'fraction', '0.65'),
        ]
        for section, key, value in mutations:
            config = protocol_defaults()
            config[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(RepresentationError):
                validate_config(config)
        for candidate in 'BCD':
            for field, value in [('revision', 'main'), ('dimension', 128)]:
                config = protocol_defaults()
                config['registry'][candidate][field] = value
                with self.assertRaises(RepresentationError):
                    validate_config(config)
            config = protocol_defaults()
            config['profiles'][candidate]['instruction'] = 'Retrieve relevant papers'
            with self.assertRaises(RepresentationError):
                validate_config(config)

    def test_outer_scoring_blocked_without_complete_sealed_choices(self):
        protocol = seal({'kind': 'scientific-protocol', 'configuration': protocol_defaults()})
        with self.assertRaisesRegex(RepresentationError, 'inner choices'):
            require_outer_choices(protocol, None)
        choices = seal({'protocol_identity': protocol['identity'],
                        'outer_winners': {}, 'deployment_preference': ['B'],
                        'state': 'inner-choices-sealed'})
        with self.assertRaises(RepresentationError):
            require_outer_choices(protocol, choices)


if __name__ == '__main__':
    unittest.main()
