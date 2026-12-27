"""Generated thermal table metadata; see scripts/build_thermal_table.py."""
from importlib.resources import files

SCALE = 100000
CHECKSUM = "53ebe1014467ec962194f6231006175d1bb7e95c61d6c393a745eb4b8221f5b7"
T_COUNT = 17
FINE_COUNT = 7
FINE_SHAPE = (59, 31)
COARSE_SHAPE = (33, 17)
GRID_BOUNDS = ((0.002, 0.2), (12.0, 20.0), (45.0, 65.0))
FINE_BOUNDS = ((12.75, 20.0), (44.375, 63.125))
DOMAIN_BOUNDS = ((0.002, 0.2), (13.0, 20.0), (45.0, 62.5))
_FILES = ('_thermal_table_values_0.inc', '_thermal_table_values_1.inc', '_thermal_table_values_2.inc', '_thermal_table_values_3.inc', '_thermal_table_values_4.inc')
LOG_VALUES = tuple(
    int(value)
    for name in _FILES
    for line in files(__package__).joinpath(name).read_text(encoding="ascii").splitlines()
    if not line.startswith("//")
    for value in line.split(",") if value.strip()
)
