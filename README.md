# srsRAN_Project

This repository is a fork of the original srsRAN project, customized for the ICC Workshop 2026.

## Repository Information

- **Forked Repository**: https://github.com/whitedevil-iith/srsRAN_Project.git
- **Original Repository**: https://github.com/srsRAN/srsRAN_Project
- **Purpose**: 5G NR gNB implementation with additional features for workshop demonstrations

## Overview

srsRAN_Project is an open-source 5G NR software radio implementation that provides a complete 5G NR gNB (gNodeB) solution. It includes:

- Complete 5G NR gNB implementation
- Support for various RF frontends
- External metrics collection (cAdvisor, Node Exporter)
- Docker containerization support
- Comprehensive testing and validation

## Features

- **5G NR Protocol Stack**: Complete implementation of 5G NR protocols
- **External Metrics**: Integration with cAdvisor and Node Exporter for system monitoring
- **Docker Support**: Pre-built Docker images for easy deployment
- **Flexible Architecture**: Support for various deployment configurations

## Quick Start

### Using Docker

```bash
# Build the Docker image
cd docker
docker build -f Dockerfile -t srsran:main ..

# Run the gNB
docker run -it srsran:main gnb --help
```

### Manual Build

```bash
# Install dependencies
./docker/scripts/install_dependencies.sh build

# Build the project
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Configuration

Example configuration files are available in the `configs/` directory. For external metrics configuration, see `apps/services/external_metrics_collector/example_config.yml`.

## Documentation

For detailed documentation, please refer to the [original srsRAN Project documentation](https://docs.srsran.com/projects/project/en/latest/).

## License

This project is licensed under the GNU Affero General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

## Contributing

This is a fork for workshop purposes. For contributions to the main srsRAN project, please visit the [original repository](https://github.com/srsRAN/srsRAN_Project).