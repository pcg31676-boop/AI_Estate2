"""
End-to-End Streamlit App Simulation using Streamlit AppTest.
Verifies authentication guard, dashboard unlock, and photo analysis tab rendering.
"""

from streamlit.testing.v1 import AppTest

print("--- [1] Testing Unauthenticated Session Gate ---")
at = AppTest.from_file("app.py", default_timeout=30)
at.run()
assert not at.exception, f"Unauthenticated session threw exception: {at.exception}"
# In unauthenticated state, login card should be rendered
login_inputs = [inp for inp in at.text_input if inp.key in {"login_identifier", "reg_username"}]
assert len(login_inputs) >= 1, "Login/Registration inputs must be rendered for unauthenticated session"
login_tab_labels = [tab.label for tab in at.tabs]
assert "👤 User Portal" in login_tab_labels, "User login portal must be available"
assert "🏢 Broker Portal" in login_tab_labels, "Broker login portal must be available"
assert "🛡️ Admin Portal" in login_tab_labels, "Admin login portal must be available"
assert any(inp.key == "broker_auth_identifier" for inp in at.text_input), "Broker sign-in must be available from the home page"
assert any(inp.key == "admin_login_identifier" for inp in at.text_input), "Admin sign-in must be available from the home page"
print(f"✔ Login gate active: {len(at.text_input)} text inputs rendered, unauthenticated session safely stopped at gate.")

print("\n--- [2] Testing Authenticated Session & Dashboard Unlock ---")
at_auth = AppTest.from_file("app.py", default_timeout=45)
at_auth.session_state["authenticated"] = True
at_auth.session_state["auth_user"] = {
    "id": 1,
    "username": "tester",
    "email": "tester@example.com",
    "last_login": "2026-11-16T22:20:00"
}
at_auth.run()
assert not at_auth.exception, f"Authenticated session threw exception: {at_auth.exception}"
hero_content = "\n".join(item.value for item in at_auth.markdown)
assert "Make your next move" in hero_content, "The user portal must render its refreshed hero"
assert "Your next estimate starts here" in hero_content, (
    "The empty-dataset hero must explain that manual valuation is ready"
)

# Verify user navbar rendered
logout_buttons = [btn for btn in at_auth.button if btn.key == "logout_btn"]
assert len(logout_buttons) == 1, "Logout button must be rendered on user navbar"
assert not any(
    btn.key == "nav_to_broker_portal_btn" for btn in at_auth.button
), "The Broker shortcut must not appear on the user navbar"
print("✔ User navbar active with Logout button")

# Verify user dashboard tabs. Broker publishing is available on its dedicated
# Streamlit page rather than embedded in the user dashboard.
tabs = at_auth.tabs
tab_labels = [t.label for t in tabs]
print(f"✔ Dashboard tabs rendered ({len(tabs)} tabs):")
for label in tab_labels:
    print(f"   - {label}")

assert "📸 AI Photo Analysis" in tab_labels, "📸 AI Photo Analysis tab must be present"
assert "Valuation" in tab_labels, "Valuation tab must be present"
assert "🏡 Nearby Properties & Land for Sale" in tab_labels, "Nearby Properties tab must be present"
assert "AI Studio" in tab_labels, "AI Studio tab must be present"
assert not any("Broker Portal" in label for label in tab_labels), "Broker Portal must remain a separate page"
assert "Photo Preview" not in tab_labels, "Redundant photo preview tab must be removed"
assert "Inspection Logs" not in tab_labels, "Saved inspection records must not appear in the user portal"
assert len(at_auth.get("camera_input")) == 2, "User valuation flows must use camera capture"
assert not at_auth.get("file_uploader"), "User portal must not allow photo file uploads"
assert any(
    "Search broker-uploaded properties near your device" in item.value
    for item in at_auth.caption
), "Broker listings must expose a GPS-based nearby search control"
search_listing_button = next(
    (
        button for button in at_auth.button
        if button.label == "Search nearby properties"
    ),
    None,
)
assert search_listing_button is not None, (
    "Broker listing cards must search the selected radius and show nearby properties"
)
search_listing_button.click().run()
assert not at_auth.exception, (
    f"Searching and showing a broker listing map threw an exception: {at_auth.exception}"
)
assert len(at_auth.session_state["_broker_listings_search_coordinates"]) == 2, (
    "Searching near a broker listing must use its GPS coordinates"
)
assert at_auth.session_state["_broker_listing_search_mode"] == "nearby", (
    "Choosing a listing must activate its nearby-property search"
)
assert "_broker_location_map_listing_key" in at_auth.session_state, (
    "The selected broker listing must be shown on a map"
)
assert any(
    "Property location and surrounding area" in item.value
    for item in at_auth.markdown
), "The selected broker listing must render its location map section"
assert not any(box.label == "Property record" for box in at_auth.selectbox), (
    "The home dataset selector must be hidden when no home records are loaded"
)
assert any(
    "No local home records are loaded" in item.value
    for item in at_auth.caption
), "Manual-entry guidance must be shown when the home dataset is empty"
estimate_button = next(
    button for button in at_auth.button
    if "Estimate Property Value" in button.label
)
estimate_button.click().run()
assert not at_auth.exception, (
    f"Manual home valuation with an empty dataset threw an exception: {at_auth.exception}"
)
assert (
    at_auth.session_state["last_valuation"]["property_name"]
    == "Manual property entry"
), "Manual home valuation must complete without a dataset record"

print("\n--- [3] Testing Admin Role Dashboard ---")
at_admin = AppTest.from_file("app.py", default_timeout=45)
at_admin.session_state["authenticated"] = True
at_admin.session_state["auth_user"] = {
    "id": 2,
    "username": "admin_test",
    "email": "admin_test@example.com",
    "role": "admin",
}
at_admin.run()
assert not at_admin.exception, f"Admin session threw exception: {at_admin.exception}"
assert any("AI Estate Admin" in item.value for item in at_admin.title), "Admin dashboard must render"
admin_tab_labels = [tab.label for tab in at_admin.tabs]
assert "👤 User Accounts" in admin_tab_labels, "Admin account overview must render"
assert "Valuation" not in admin_tab_labels, "Admin users must not be sent into the user dashboard"

print("\n--- [4] Testing Dedicated Broker Portal Page ---")
at_broker_page = AppTest.from_file("pages/1_Broker_Portal.py", default_timeout=45)
at_broker_page.run()
assert not at_broker_page.exception, f"Broker page threw exception: {at_broker_page.exception}"
assert any(
    inp.key == "broker_auth_identifier" for inp in at_broker_page.text_input
), "Dedicated broker page must render broker sign-in"

print("\n--- [5] Testing Homepage Broker Sign-In Routing ---")
at_broker_login = AppTest.from_file("app.py", default_timeout=45)
at_broker_login.run()
demo_login_button = next(
    button for button in at_broker_login.button
    if button.key == "broker_demo_login_btn"
)
demo_login_button.click().run()
assert not at_broker_login.exception, (
    f"Homepage broker sign-in threw an exception: {at_broker_login.exception}"
)
assert any(
    "Broker Portal" in item.value for item in at_broker_login.title
), "Homepage broker sign-in must open the Broker Portal"
assert at_broker_login.session_state["broker_authenticated"] is True

print("\n🎉 ALL STREAMLIT APP TESTS PASSED WITH 100% SUCCESS!")
