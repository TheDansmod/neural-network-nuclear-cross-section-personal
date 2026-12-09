# Copyright (C) 2026 Danish Mohammad
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for
# more details.
#
# You should have received a copy of the GNU General Public License along with
# this program. If not, see <https://www.gnu.org/licenses/>.

"""Consolidated, immutable application configuration."""

from dataclasses import dataclass, field

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.config.logs import LogConfig
from nn_nuclear_xs.config.talys import TalysConfig


@dataclass(frozen=True)
class AppConfig:
    """All configs together. Instances are immutable; creating one has no side effects."""

    log_config: LogConfig = field(default_factory=LogConfig)
    data: DataConfig = field(default_factory=DataConfig)
    talys: TalysConfig = field(default_factory=TalysConfig)


cfg = AppConfig()
