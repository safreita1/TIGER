def pytest_configure(config):
    config.addinivalue_line('markers', 'quick: verify the installation on small graphs')
