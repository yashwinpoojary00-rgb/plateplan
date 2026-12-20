"""Shared inputs known at the morning cooking decision."""
ID = "service_id"
TARGET = "demand"
CAPACITY = 300
NUMERIC = {
"expected_attendance": ("Expected people on campus", 0, 400, 220),
"preorders": ("Preorders at planning cutoff", 0, 150, 30),
}
CATEGORY = {
"weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
"menu": ["Rice Meal", "Biryani", "Chapati Meal"],
"event": ["No", "Yes"],
"weather": ["Clear", "Rain"],
}
FEATURES = [*NUMERIC, *CATEGORY]