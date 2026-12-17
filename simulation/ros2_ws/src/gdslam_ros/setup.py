from glob import glob
from pathlib import Path

from setuptools import setup

PKG = "gdslam_ros"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
(HERE / PKG / "_repo.py").write_text(f'ROOT = r"{REPO}"\n', encoding="utf-8")

setup(
    name=PKG,
    version="0.1.0",
    packages=[PKG],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PKG}"]),
        (f"share/{PKG}", ["package.xml"]),
        (f"share/{PKG}/launch", glob("launch/*.py")),
        (f"share/{PKG}/urdf", glob("urdf/*")),
        (f"share/{PKG}/worlds", glob("worlds/*")),
        (f"share/{PKG}/rviz", glob("rviz/*")),
        (f"share/{PKG}/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Konu 14 grubu",
    maintainer_email="team@example.com",
    description="GNSS-denied localization and SLAM in Gazebo",
    license="MIT",
    entry_points={
        "console_scripts": [
            "estimator_node = gdslam_ros.estimator_node:main",
            "fault_injector_node = gdslam_ros.fault_injector_node:main",
            "route_follower_node = gdslam_ros.route_follower_node:main",
        ],
    },
)
