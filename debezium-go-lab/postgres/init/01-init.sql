CREATE TABLE public.orders (
    id BIGSERIAL PRIMARY KEY,
    customer_name VARCHAR(100) NOT NULL,
    total_amount NUMERIC(12, 2) NOT NULL,
    status VARCHAR(30) NOT NULL DEFAULT 'PENDING',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE public.orders REPLICA IDENTITY FULL;

CREATE PUBLICATION booking_publication
FOR TABLE public.orders;

INSERT INTO public.orders (
    customer_name,
    total_amount,
    status
)
VALUES (
    'Nguyen Van A',
    500000,
    'PENDING'
);