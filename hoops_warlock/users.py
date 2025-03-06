from hoops_warlock.db import User, session


def get_user_by_id(user_id: str) -> User:
    user = session.query(User).filter(User.id == user_id).first()
    if (user := session.query(User).filter(User.id == user_id).first()) is None:
        raise ValueError(f'User not found: {user_id}')
    return user

def update_user(user: User):
    session.add(user)
    session.commit()
    session.refresh(user)
    return user

