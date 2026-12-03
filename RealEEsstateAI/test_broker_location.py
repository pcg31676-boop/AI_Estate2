import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import broker_manager
from broker_portal_ui import (
    _city_key,
    _filter_broker_listings_by_query,
    _is_new_broker_map_click,
    _store_broker_pin,
    _sync_broker_pin_from_coordinate_inputs,
)


class BrokerLocationTests(unittest.TestCase):
    def test_map_and_coordinate_inputs_stay_synchronized(self):
        state = {}
        _store_broker_pin(state, 14.45, 75.92)
        self.assertEqual((state["broker_pin_lat"], state["broker_pin_lon"]), (14.45, 75.92))

        state["broker_lat_input"] = 12.97
        state["broker_lon_input"] = 77.59
        _sync_broker_pin_from_coordinate_inputs(state)
        self.assertEqual((state["broker_pin_lat"], state["broker_pin_lon"]), (12.97, 77.59))

    def test_stale_map_click_is_ignored_after_pin_changes(self):
        state = {}
        self.assertTrue(_is_new_broker_map_click(state, 14.45, 75.92))
        _store_broker_pin(state, 12.97, 77.59)
        self.assertFalse(_is_new_broker_map_click(state, 14.45, 75.92))

    def test_map_clicks_can_be_tracked_independently_per_listing(self):
        state = {}
        self.assertTrue(
            _is_new_broker_map_click(
                state,
                14.45,
                75.92,
                state_key="_listing_a_map_click",
            )
        )
        self.assertTrue(
            _is_new_broker_map_click(
                state,
                14.45,
                75.92,
                state_key="_listing_b_map_click",
            )
        )
        self.assertFalse(
            _is_new_broker_map_click(
                state,
                14.45,
                75.92,
                state_key="_listing_a_map_click",
            )
        )

    def test_coordinate_update_persists_only_valid_gps(self):
        listing = {
            "listing_id": "BRK-TEST-LOCATION",
            "latitude": 12.9716,
            "longitude": 77.5946,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            listings_file = data_dir / "listings.json"
            listings_file.write_text(json.dumps([listing]), encoding="utf-8")
            with (
                patch.object(broker_manager, "BROKER_DATA_DIR", data_dir),
                patch.object(broker_manager, "PHOTOS_DIR", data_dir / "photos"),
                patch.object(broker_manager, "LISTINGS_FILE", listings_file),
            ):
                updated = broker_manager.update_broker_listing_location(
                    "BRK-TEST-LOCATION",
                    14.45,
                    75.92,
                )
                self.assertTrue(updated)
                saved = json.loads(listings_file.read_text(encoding="utf-8"))[0]
                self.assertEqual((saved["latitude"], saved["longitude"]), (14.45, 75.92))

                with self.assertRaises(ValueError):
                    broker_manager.update_broker_listing_location(
                        "BRK-TEST-LOCATION",
                        91,
                        75.92,
                    )

    def test_city_spelling_aliases_match(self):
        self.assertEqual(_city_key("Bangalore"), _city_key("Bengaluru"))
        self.assertEqual(_city_key("Davanagere"), _city_key("Davangere"))

    def test_broker_listing_search_matches_location_and_property_details(self):
        listings = [
            {
                "city": "Bengaluru",
                "address": "Whitefield",
                "property_type": "Apartment",
                "bedrooms": 2,
                "amenities": ["Covered Parking"],
            },
            {
                "city": "Davangere",
                "address": "Vidyanagar",
                "property_type": "Villa",
                "bedrooms": 4,
            },
        ]

        self.assertEqual(
            _filter_broker_listings_by_query(listings, "WHITEFIELD 2 BHK"),
            [listings[0]],
        )
        self.assertEqual(
            _filter_broker_listings_by_query(listings, "covered parking"),
            [listings[0]],
        )
        self.assertEqual(
            _filter_broker_listings_by_query(listings, "no matching area"),
            [],
        )

    def test_seeded_davangere_listings_are_not_mapped_to_bengaluru(self):
        davangere_listings = broker_manager.get_nearby_broker_listings(
            14.4667,
            75.9167,
            radius_km=5.0,
        )
        bengaluru_listings = broker_manager.get_nearby_broker_listings(
            12.9716,
            77.5946,
            radius_km=5.0,
        )

        davangere_seed_ids = {
            "BRK-20261201-8953A3",
            "BRK-20261201-1B1F23",
        }
        self.assertTrue(
            davangere_seed_ids.issubset(
                {item["listing_id"] for item in davangere_listings}
            )
        )
        self.assertFalse(
            davangere_seed_ids.intersection(
                {item["listing_id"] for item in bengaluru_listings}
            )
        )


if __name__ == "__main__":
    unittest.main()
