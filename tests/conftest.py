import pytest
from cryptography.fernet import Fernet
from webapp.app import create_app


@pytest.fixture
def app(tmp_path):
    return create_app({'TESTING': True, 'DATABASE': str(tmp_path / 'test.sqlite3'),
                       'SECRET_KEY': 'test-secret', 'TOKEN_ENCRYPTION_KEY': Fernet.generate_key(),
                       'BASE_URL': '', 'SPOTIFY_CLIENT_ID': 'spotify-test',
                       'SPOTIFY_CLIENT_SECRET': 'spotify-secret',
                       'STRAVA_CLIENT_ID': 'strava-test', 'STRAVA_CLIENT_SECRET': 'strava-secret'})


@pytest.fixture
def client(app):
    return app.test_client()


def form(client, **values):
    client.get('/')
    with client.session_transaction() as session:
        csrf = session['csrf']
    return {'csrf_token': csrf, **values}


def demo_plan(client, **values):
    response = client.post('/generate', data=form(client, demo='1', duration='30', intent='easy',
                                                 request_key='test-request-key-12345', **values))
    assert response.status_code == 302
    return response.location
