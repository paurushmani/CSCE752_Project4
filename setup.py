from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'proj4'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # INSTALL LAUNCH FILES HERE
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='regoparker',
    maintainer_email='regoparker@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'localization_node = proj4.localizationNode:main',
            'map_publisher = proj4.mapPublisher:main'
        ],
    },
)
