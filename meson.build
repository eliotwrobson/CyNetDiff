project('cynetdiff', 'cython', 'c',
  version : run_command('tools/version.py', check : true).stdout().strip(),
  meson_version : '>= 1.1',
  default_options : ['warning_level=3']
)

python = import('python').find_installation('python3', pure: false)

if python.language_version().version_compare('< 3.10')
  error('Requires Python >= 3.10')
endif

python_dep = python.dependency()

package_name = 'cynetdiff'
# Path to your Python package sources relative to meson.build
package_source_dir = 'src' / package_name

# Install the Cython extension module
python.extension_module(
    'models',
    package_source_dir / 'models.pyx',
    dependencies: [python_dep],
    override_options : ['cython_language=cpp'],
    install: true,
    subdir: 'cynetdiff',
    cpp_args: ['-Wno-pedantic'],
)

# Install pure python files
install_subdir(
  package_source_dir,
  install_dir: python.get_install_dir()
)
